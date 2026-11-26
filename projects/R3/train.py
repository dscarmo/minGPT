"""Train the R3 GPT-2 baseline on TinyStories.

From the repo root:

    uv run python projects/R3/train.py

Metrics and the HTML report land in projects/R3/runs/<name>/dvclive/report.html.
"""

import argparse
import time
from pathlib import Path

import lightning as L
import torch
from dvclive.lightning import DVCLiveLogger
from lightning.pytorch.callbacks import Callback, LearningRateMonitor, ModelCheckpoint

from data import TOKENIZER_NAME, load_hf_token, make_loaders, prepare
from gpt import GPTConfig, LitGPT, mlp_dimensions

HERE = Path(__file__).resolve().parent


def parse_args():
    p = argparse.ArgumentParser(
        description="R3 GPT-2 baseline on TinyStories",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--steps", type=int, default=20_000, help="optimizer steps; cosine runs over this budget")
    p.add_argument("--batch-size", type=int, default=64, help="sequences per step")
    p.add_argument("--block-size", type=int, default=256, help="context length")
    p.add_argument("--lr", type=float, default=6e-4, help="peak AdamW learning rate")
    p.add_argument("--weight-decay", type=float, default=0.1, help="decay on matrix weights only")
    p.add_argument("--warmup", type=int, default=None, help="warmup steps; None means 2%% of --steps")
    p.add_argument("--val-every", type=int, default=500, help="validate, sample, and checkpoint every N steps")
    p.add_argument("--max-stories", type=int, default=None, help="cap each split; None is the full corpus")
    p.add_argument("--num-workers", type=int, default=2, help="data loader workers")
    p.add_argument("--r3", action="store_true", help="embedding size 3; same 3 layers and 3 heads as the baseline")
    p.add_argument("--r3-14m", action="store_true", help="width-3 attention, shared map to 1024, then a private self-attention in that space")
    p.add_argument("--run-name", default=None, help="subdirectory of projects/R3/runs; omit for baseline, r3, or r3_14M")
    p.add_argument("--seed", type=int, default=1337, help="torch and numpy seed")
    p.add_argument("--resume", action="store_true", help="continue from runs/<name>/checkpoints/last.ckpt")
    p.add_argument("--prepare-only", action="store_true", help="tokenize and exit")
    p.add_argument("--sample-tokens", type=int, default=80, help="tokens to generate after each validation")
    return p.parse_args()


class TokenThroughput(Callback):
    def on_train_start(self, trainer, pl_module):
        self._t = time.perf_counter()
        self._tokens = 0

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        self._tokens += batch[0].numel()
        if trainer.global_step == 0 or trainer.global_step % trainer.log_every_n_steps != 0:
            return
        now = time.perf_counter()
        dt = now - self._t
        if dt > 0:
            pl_module.log("train/tokens_per_s", self._tokens / dt, on_step=True, on_epoch=False, prog_bar=True)
        self._t = now
        self._tokens = 0


class SampleStories(Callback):
    def __init__(self, out_dir: Path, n_tokens: int):
        self.out_dir = out_dir
        self.n_tokens = n_tokens
        self._tokenizer = None

    def _tok(self):
        if self._tokenizer is None:
            from transformers import GPT2TokenizerFast
            self._tokenizer = GPT2TokenizerFast.from_pretrained(TOKENIZER_NAME, token=load_hf_token())
        return self._tokenizer

    def on_validation_end(self, trainer, pl_module):
        if trainer.sanity_checking or trainer.global_rank != 0 or self.n_tokens <= 0:
            return
        tokenizer = self._tok()
        prompt = "Once upon a time"
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        idx = torch.tensor([ids], dtype=torch.long, device=pl_module.device)
        was_training = pl_module.training
        pl_module.eval()
        out = pl_module.model.generate(idx, max_new_tokens=self.n_tokens)
        text = tokenizer.decode(out[0].tolist())
        if was_training:
            pl_module.train()
        self.out_dir.mkdir(parents=True, exist_ok=True)
        path = self.out_dir / f"step_{trainer.global_step:07d}.txt"
        path.write_text(text + "\n")
        print(f"\n--- sample @ {trainer.global_step} ---\n{text}\n")


def _count_parameters(config: GPTConfig) -> int:
    """Parameter count of GPT(config), without building the module."""
    d = config.n_embd
    n = config.vocab_size * d + config.block_size * d + 2 * d
    attn = (d * 3 * d + 3 * d) + (d * d + d)
    if config.world_dim:
        w = config.world_dim
        n += d * w + w
        inner_attn = (w * 3 * w + 3 * w) + (w * w + w)
        mlp = inner_attn + 2 * w + (w * d + d)
    else:
        dims = mlp_dimensions(config)
        mlp = sum(a * b + b for a, b in zip(dims, dims[1:]))
    per_layer = attn + 2 * (2 * d) + mlp
    return n + config.n_layer * per_layer


def build_config(block_size: int, r3: bool, r3_14m: bool) -> GPTConfig:
    if r3:
        return GPTConfig(block_size=block_size, n_embd=3)
    if not r3_14m:
        return GPTConfig(block_size=block_size)
    # Width-3 attention stays. After the shared lift, each block runs its own 1024-d self-attention.
    target = _count_parameters(GPTConfig(block_size=block_size))
    best = None
    best_gap = None
    for layers in range(1, 40):
        cfg = GPTConfig(
            block_size=block_size,
            n_embd=3,
            n_layer=layers,
            world_dim=1024,
            world_heads=16,
        )
        gap = abs(_count_parameters(cfg) - target)
        if best_gap is not None and gap > best_gap:
            break
        best, best_gap = cfg, gap
    return best


def main():
    args = parse_args()
    if args.r3 and args.r3_14m:
        raise SystemExit("pass only one of --r3 and --r3-14m")
    if args.run_name is None:
        args.run_name = "r3_14M" if args.r3_14m else "r3" if args.r3 else "baseline"
    warmup = args.warmup if args.warmup is not None else max(1, int(0.02 * args.steps))
    val_every = min(args.val_every, args.steps)
    L.seed_everything(args.seed, workers=True)

    data_dir = HERE / "data"
    tag = prepare(data_dir, max_stories=args.max_stories)
    if args.prepare_only:
        print(f"tokens ready: {data_dir} ({tag})")
        return

    run_dir = HERE / "runs" / args.run_name
    report = run_dir / "dvclive" / "report.html"
    config = build_config(args.block_size, r3=args.r3, r3_14m=args.r3_14m)
    model = LitGPT(config, lr=args.lr, weight_decay=args.weight_decay, warmup_steps=warmup, max_steps=args.steps)
    n_params = model.model.num_parameters()
    if config.world_dim:
        detail = (
            f"inner attn {config.world_dim}/{config.world_heads} heads  "
            f"shared map: {config.n_embd} -> {config.world_dim}"
        )
    else:
        detail = "mlp: " + " -> ".join(str(width) for width in mlp_dimensions(config))
    print(
        f"parameters: {n_params / 1e6:.2f}M  width: {config.n_embd}  "
        f"layers: {config.n_layer}  heads: {config.n_head}  {detail}"
    )
    print(f"report: {report}")

    # Live() calls dvc's Repo.init when the git repo has no .dvc directory.
    import dvclive.live as _dvclive
    _dvclive.get_dvc_repo = lambda: None

    logger = DVCLiveLogger(
        run_name=args.run_name,
        dir=str(run_dir / "dvclive"),
        report="html",
        save_dvc_exp=False,
        dvcyaml=False,
    )
    ckpt_dir = run_dir / "checkpoints"
    callbacks = [
        LearningRateMonitor(logging_interval="step"),
        TokenThroughput(),
        SampleStories(run_dir / "samples", args.sample_tokens),
        ModelCheckpoint(
            dirpath=ckpt_dir,
            filename="last",
            every_n_train_steps=max(val_every, 1),
            save_top_k=1,
            enable_version_counter=False,
        ),
        ModelCheckpoint(
            dirpath=ckpt_dir,
            filename="best",
            monitor="val/loss",
            mode="min",
            save_top_k=1,
            enable_version_counter=False,
        ),
    ]
    use_gpu = torch.cuda.is_available()
    trainer = L.Trainer(
        default_root_dir=str(run_dir),
        max_steps=args.steps,
        max_epochs=-1,
        val_check_interval=val_every,
        log_every_n_steps=1 if args.steps < 20 else 10,
        gradient_clip_val=1.0,
        precision="16-mixed" if use_gpu else "32-true",
        accelerator="gpu" if use_gpu else "cpu",
        devices=1,
        logger=logger,
        callbacks=callbacks,
        num_sanity_val_steps=0,
        enable_progress_bar=True,
    )
    datamodule = make_loaders(data_dir, tag, args.block_size, args.batch_size, args.num_workers)
    ckpt_path = None
    if args.resume:
        ckpt_path = ckpt_dir / "last.ckpt"
        if not ckpt_path.exists():
            raise SystemExit(f"--resume found no checkpoint at {ckpt_path}")
    trainer.fit(model, datamodule=datamodule, ckpt_path=str(ckpt_path) if ckpt_path else None)
    print(f"report: {report}")


if __name__ == "__main__":
    main()
