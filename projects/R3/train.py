"""Train the R3 GPT-2 baseline on TinyStories.

From the repo root:

    uv run python projects/R3/train.py
    uv run python projects/R3/train.py --r3255
    uv run python projects/R3/train.py --r3-world-1024-vocab-255
    uv run python projects/R3/train.py --r3-world-1024-vocab-255 --radius --float32 --fit-free-gb 1 --weight-decay 0 --steps 100000 --val-every 2000

Scalars go to projects/R3/runs/<name>/tb as TensorBoard event files.
Compare runs here, not in the TensorBoard UI:

    uv run python projects/R3/dashboard.py
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path

# Width-3 attention has head dim 1, so the memory-efficient kernel refuses it
# and the math kernel allocates one big score workspace. Expandable segments
# are what let the largest fitting batch actually take that block.
if "--r3255" in sys.argv and "PYTORCH_CUDA_ALLOC_CONF" not in os.environ:
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import lightning as L
import torch
from lightning.pytorch.callbacks import Callback, EarlyStopping, LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger

from data import BYTE_VOCAB, TOKENIZER_NAME, load_hf_token, make_loaders, prepare
from gpt import GPTConfig, LitGPT, mean_pairwise_l2, mlp_dimensions

# Largest pure-R3 batch (width 3, 3 layers, 3 heads, context 256, vocab 255)
# that finished a real training step on this RTX 2060 Super. Head dim is 1, so
# only the math attention kernel runs, and its score workspace is about
# batch * 3 * 256 * 256 * 4 bytes. Batch 1464 died asking for 1.07 GiB of that
# workspace while 1.1 GiB still looked free. The trainer at batch 1440 reserved
# 6.54 GiB of the 7.60 GiB CUDA heap. The desktop holds the rest, so a 7.5 GiB
# process allocation does not fit.
R3255_BATCH = 1440

HERE = Path(__file__).resolve().parent


def parse_args():
    p = argparse.ArgumentParser(
        description="R3 GPT-2 baseline on TinyStories",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--steps", type=int, default=20_000, help="optimizer steps; cosine runs over this budget")
    p.add_argument("--batch-size", type=int, default=None, help="sequences per step; r3255 defaults to the largest batch that fit")
    p.add_argument("--block-size", type=int, default=256, help="context length")
    p.add_argument("--lr", type=float, default=6e-4, help="peak AdamW learning rate")
    p.add_argument("--weight-decay", type=float, default=0.1, help="decay on matrix weights only")
    p.add_argument("--warmup", type=int, default=None, help="warmup steps; None means 2%% of --steps")
    p.add_argument("--val-every", type=int, default=500, help="validate, sample, and checkpoint every N steps")
    p.add_argument("--max-stories", type=int, default=None, help="cap each split; None is the full corpus")
    p.add_argument("--num-workers", type=int, default=2, help="data loader workers")
    p.add_argument("--r3", action="store_true", help="embedding size 3; same 3 layers and 3 heads as the baseline")
    p.add_argument("--r3-14m", action="store_true", help="width-3 attention, shared map to 1024, then a private self-attention in that space")
    p.add_argument("--r3255", action="store_true", help="pure width-3 model; vocabulary is the 255 bytes, with no unknown token")
    p.add_argument(
        "--r3-world-1024",
        action="store_true",
        help="width-3 attention, shared maps both ways between 3 and 1024, private attention in that space, GPT-2 vocabulary",
    )
    p.add_argument(
        "--r3-world-1024-vocab-255",
        action="store_true",
        help="width-3 attention, shared maps both ways between 3 and 1024, private attention in that space, 255-byte vocabulary",
    )
    p.add_argument(
        "--embed-spread",
        type=float,
        default=0.0,
        help="subtract this times the mean pairwise distance of the width-3 token table. 0 leaves training as cross-entropy. The logged loss stays cross-entropy either way",
    )
    p.add_argument(
        "--probe-only",
        action="store_true",
        help="with --fit-free-gb, print the chosen batch and exit",
    )
    p.add_argument(
        "--early-stop-patience",
        type=int,
        default=None,
        help="stop after this many validations with no val-loss improvement; 0 disables. r3255 defaults to 4",
    )
    p.add_argument("--run-name", default=None, help="subdirectory of projects/R3/runs; omit for baseline, r3, or r3_14M")
    p.add_argument("--seed", type=int, default=1337, help="torch and numpy seed")
    p.add_argument("--resume", action="store_true", help="continue from runs/<name>/checkpoints/last.ckpt")
    p.add_argument("--prepare-only", action="store_true", help="tokenize and exit")
    p.add_argument("--sample-tokens", type=int, default=80, help="tokens to generate after each validation")
    p.add_argument("--double", action="store_true", help="train in float64. The default on a GPU stays fp16 mixed")
    p.add_argument("--float32", action="store_true", help="train in IEEE float32. The default on a GPU stays fp16 mixed")
    p.add_argument(
        "--fit-free-gb",
        type=float,
        default=None,
        help="with --float32, pick the largest batch that leaves about this many GiB free on the GPU",
    )
    p.add_argument(
        "--radius",
        action="store_true",
        help="shared world maps scale by a learned power of the input length, and the width-3 stream has no LayerNorm",
    )
    p.add_argument(
        "--no-residual-norm",
        action="store_true",
        help="drop LayerNorm on the width-3 stream and keep the shared maps linear. Requires a world-1024 model. --radius already drops that norm",
    )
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
    def __init__(self, out_dir: Path, n_tokens: int, byte_level: bool = False):
        self.out_dir = out_dir
        self.n_tokens = n_tokens
        self.byte_level = byte_level
        self._tokenizer = None

    def _tok(self):
        if self._tokenizer is None:
            from transformers import GPT2TokenizerFast
            self._tokenizer = GPT2TokenizerFast.from_pretrained(TOKENIZER_NAME, token=load_hf_token())
        return self._tokenizer

    def on_validation_end(self, trainer, pl_module):
        if trainer.sanity_checking or trainer.global_rank != 0 or self.n_tokens <= 0:
            return
        prompt = "Once upon a time"
        if self.byte_level:
            ids = list(prompt.encode("utf-8"))
        else:
            ids = self._tok().encode(prompt, add_special_tokens=False)
        idx = torch.tensor([ids], dtype=torch.long, device=pl_module.device)
        was_training = pl_module.training
        pl_module.eval()
        out = pl_module.model.generate(idx, max_new_tokens=self.n_tokens)
        if self.byte_level:
            text = bytes(int(token) for token in out[0].tolist()).decode("utf-8", errors="replace")
        else:
            text = self._tok().decode(out[0].tolist())
        if was_training:
            pl_module.train()
        self.out_dir.mkdir(parents=True, exist_ok=True)
        path = self.out_dir / f"step_{trainer.global_step:07d}.txt"
        path.write_text(text + "\n", encoding="utf-8")
        print(f"\n--- sample @ {trainer.global_step} ---\n{text}\n")


class PeakMemory(Callback):
    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if trainer.global_step != 1 or not torch.cuda.is_available():
            return
        reserved = torch.cuda.max_memory_reserved() / 1024**3
        allocated = torch.cuda.max_memory_allocated() / 1024**3
        free, total = torch.cuda.mem_get_info()
        dtype = next(pl_module.parameters()).dtype
        extra = ""
        if dtype == torch.float64:
            extra = ", dtype float64"
        elif dtype == torch.float32:
            extra = ", dtype float32"
        print(
            f"vram after step 1: reserved {reserved:.2f} GiB, allocated {allocated:.2f} GiB, "
            f"free {free / 1024**3:.2f} of {total / 1024**3:.2f} GiB{extra}",
            flush=True,
        )


def _count_parameters(config: GPTConfig) -> int:
    """Parameter count of GPT(config), without building the module."""
    d = config.n_embd
    n = config.vocab_size * d + config.block_size * d
    if config.residual_norm:
        n += 2 * d
    attn = (d * 3 * d + 3 * d) + (d * d + d)
    if config.world_dim:
        w = config.world_dim
        n += d * w + w
        if config.token_radius:
            n += w
        inner_attn = (w * 3 * w + 3 * w) + (w * w + w)
        back = 0 if config.shared_from_world else w * d + d
        if config.shared_from_world:
            n += w * d + d
            if config.token_radius:
                n += d
        mlp = inner_attn + 2 * w + back
    else:
        dims = mlp_dimensions(config)
        mlp = sum(a * b + b for a, b in zip(dims, dims[1:]))
    layer_norm = 2 * (2 * d) if config.residual_norm else 0
    per_layer = attn + layer_norm + mlp
    return n + config.n_layer * per_layer


def build_config(
    block_size: int,
    r3: bool,
    r3_14m: bool,
    r3255: bool,
    r3_world: bool,
    radius: bool = False,
    residual_norm: bool | None = None,
    world_byte: bool = False,
) -> GPTConfig:
    if r3_world:
        if residual_norm is None:
            residual_norm = not radius
        return GPTConfig(
            block_size=block_size,
            n_embd=3,
            n_layer=3,
            vocab_size=BYTE_VOCAB if world_byte else 50257,
            world_dim=1024,
            world_heads=16,
            shared_from_world=True,
            residual_norm=residual_norm,
            token_radius=radius,
        )
    if r3255:
        return GPTConfig(block_size=block_size, n_embd=3, vocab_size=BYTE_VOCAB)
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


def _full_float32() -> None:
    """IEEE float32. On Ampere and later the default matmul can be TF32, whose products keep 10 mantissa bits."""
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def _fit_batch_size(
    config: GPTConfig,
    lr: float,
    weight_decay: float,
    warmup: int,
    steps: int,
    leave_free_gb: float,
    embed_spread: float = 0.0,
) -> int:
    """Largest batch whose training step leaves about leave_free_gb GiB unused on the card."""
    device = torch.device("cuda")
    leave = int(leave_free_gb * 1024**3)
    model = LitGPT(
        config,
        lr=lr,
        weight_decay=weight_decay,
        warmup_steps=warmup,
        max_steps=steps,
        embed_spread=embed_spread,
    ).to(device)
    model.train()
    opt = model.configure_optimizers()["optimizer"]

    def run_step(batch: int) -> int:
        idx = torch.randint(0, config.vocab_size, (batch, config.block_size), device=device)
        targets = torch.randint(0, config.vocab_size, (batch, config.block_size), device=device)
        opt.zero_grad(set_to_none=True)
        _logits, loss = model.model(idx, targets)
        if embed_spread:
            loss = loss - embed_spread * mean_pairwise_l2(model.model.wte.weight)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        torch.cuda.synchronize()
        return torch.cuda.max_memory_reserved()

    def measure(batch: int) -> int | None:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            return run_step(batch)
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            return None

    if measure(8) is None:
        raise SystemExit("float32 probe ran out of memory at batch 8")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    free, total = torch.cuda.mem_get_info()
    base = torch.cuda.memory_reserved()
    others = max(0, total - free - base)
    budget = total - others - leave
    if budget <= base:
        raise SystemExit(
            f"weights already reserve {base / 1024**3:.2f} GiB; "
            f"leaving {leave_free_gb:g} GiB free leaves no room for a batch"
        )

    probe = 32
    peak = measure(probe)
    if peak is None or peak <= base:
        raise SystemExit(f"float32 probe could not measure batch {probe}")
    marginal = max(1, (peak - base) // probe)
    batch = max(probe, int((budget - base) // marginal))
    accepted = None
    for _ in range(6):
        peak = measure(batch)
        if peak is None:
            report = "out of memory"
        else:
            left = (total - others - peak) / 1024**3
            report = f"reserved {peak / 1024**3:.2f} GiB, about {left:.2f} GiB left"
        print(f"batch probe {batch}: {report}", flush=True)
        if peak is None or peak > budget or peak <= base:
            if peak is None or peak <= base:
                nxt = max(1, int(batch * 0.7))
            else:
                slope = max(1, (peak - base) // batch)
                nxt = int((budget - base) // slope)
            if nxt >= batch:
                nxt = batch - 1
            if nxt < 1:
                break
            batch = nxt
            continue
        accepted = batch
        gap = budget - peak
        if gap <= int(0.5 * 1024**3):
            break
        marginal = max(1, (peak - base) // batch)
        extra = int(gap // marginal)
        if extra < 1:
            break
        batch += extra
    del model, opt
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    if accepted is None:
        raise SystemExit("float32 probe found no batch that leaves the requested free memory")
    print(
        f"batch: {accepted}  (leave about {leave_free_gb:g} GiB free on a {total / 1024**3:.2f} GiB card)",
        flush=True,
    )
    return accepted


def main():
    args = parse_args()
    world = args.r3_world_1024 or args.r3_world_1024_vocab_255
    chosen = sum(bool(flag) for flag in (args.r3, args.r3_14m, args.r3255, args.r3_world_1024, args.r3_world_1024_vocab_255))
    if chosen > 1:
        raise SystemExit("pass only one of --r3, --r3-14m, --r3255, --r3-world-1024, and --r3-world-1024-vocab-255")
    if args.radius and not world:
        raise SystemExit("--radius requires --r3-world-1024 or --r3-world-1024-vocab-255")
    if args.no_residual_norm and not world:
        raise SystemExit("--no-residual-norm requires --r3-world-1024 or --r3-world-1024-vocab-255")
    if args.embed_spread < 0:
        raise SystemExit("--embed-spread must be >= 0")
    if args.probe_only and args.fit_free_gb is None:
        raise SystemExit("--probe-only requires --fit-free-gb")
    if args.double and args.float32:
        raise SystemExit("pass only one of --double and --float32")
    if args.fit_free_gb is not None and not args.float32:
        raise SystemExit("--fit-free-gb requires --float32")
    if args.fit_free_gb is not None and args.fit_free_gb <= 0:
        raise SystemExit("--fit-free-gb must be positive")
    byte_level = args.r3255 or args.r3_world_1024_vocab_255
    if args.batch_size is None:
        args.batch_size = R3255_BATCH if args.r3255 else 64
    if args.early_stop_patience is None:
        args.early_stop_patience = 4 if args.r3255 else 0
    if args.run_name is None:
        if args.r3_world_1024:
            args.run_name = "r3_world_1024_gpt2"
            if args.float32:
                args.run_name += "_32bit"
            if args.no_residual_norm:
                args.run_name += "_nonorm"
            if args.embed_spread:
                args.run_name += "_spread"
        elif args.radius and args.float32:
            args.run_name = "r3_world_1024_radius_32bit"
        elif args.radius and args.double:
            args.run_name = "r3_world_1024_radius_64bit"
        elif args.radius:
            args.run_name = "r3_world_1024_radius"
        elif args.no_residual_norm and args.float32:
            args.run_name = "r3_world_1024_nonorm_32bit"
        elif args.no_residual_norm:
            args.run_name = "r3_world_1024_nonorm"
        elif args.r3_world_1024_vocab_255:
            args.run_name = "r3_world_1024_vocab_255"
        elif args.r3255:
            args.run_name = "r3255"
        elif args.r3_14m:
            args.run_name = "r3_14M"
        elif args.r3:
            args.run_name = "r3"
        else:
            args.run_name = "baseline"
    warmup = args.warmup if args.warmup is not None else max(1, int(0.02 * args.steps))
    val_every = min(args.val_every, args.steps)
    L.seed_everything(args.seed, workers=True)

    data_dir = HERE / "data"
    kind = "byte255" if byte_level else "gpt2"
    tag = prepare(data_dir, max_stories=args.max_stories, kind=kind)
    if args.prepare_only:
        print(f"tokens ready: {data_dir} ({tag})")
        return

    run_dir = HERE / "runs" / args.run_name
    if args.float32:
        _full_float32()
    config = build_config(
        args.block_size,
        r3=args.r3,
        r3_14m=args.r3_14m,
        r3255=args.r3255,
        r3_world=world,
        radius=args.radius,
        residual_norm=not (args.radius or args.no_residual_norm),
        world_byte=args.r3_world_1024_vocab_255,
    )
    if args.embed_spread and config.n_embd != 3:
        raise SystemExit("--embed-spread is for the width-3 token table")
    if args.fit_free_gb is not None:
        if not torch.cuda.is_available():
            raise SystemExit("--fit-free-gb needs a GPU")
        args.batch_size = _fit_batch_size(
            config,
            lr=args.lr,
            weight_decay=args.weight_decay,
            warmup=warmup,
            steps=args.steps,
            leave_free_gb=args.fit_free_gb,
            embed_spread=args.embed_spread,
        )
        L.seed_everything(args.seed, workers=True)
    if args.probe_only:
        return
    n_params = _count_parameters(config)
    model = LitGPT(
        config,
        lr=args.lr,
        weight_decay=args.weight_decay,
        warmup_steps=warmup,
        max_steps=args.steps,
        n_params=n_params,
        batch_size=args.batch_size,
        tokenizer="byte255" if byte_level else TOKENIZER_NAME,
        embed_spread=args.embed_spread,
    )
    counted = model.model.num_parameters()
    if counted != n_params:
        n_params = counted
        model.hparams["n_params"] = counted
    model.hparams["batch_size"] = args.batch_size
    model.hparams["tokenizer"] = "byte255" if byte_level else TOKENIZER_NAME
    count = f"{n_params / 1e6:.2f}M" if n_params >= 1_000_000 else f"{n_params:,}"
    if config.world_dim:
        back = "shared" if config.shared_from_world else "private"
        detail = (
            f"inner attn {config.world_dim}/{config.world_heads} heads  "
            f"shared {config.n_embd} -> {config.world_dim}, {back} {config.world_dim} -> {config.n_embd}"
        )
        if not config.residual_norm:
            detail += "  no residual norm"
        if config.token_radius:
            detail += "  radius exponents on both shared maps"
        elif config.shared_from_world:
            detail += "  linear shared maps"
    else:
        detail = "mlp: " + " -> ".join(str(width) for width in mlp_dimensions(config))
    if args.embed_spread:
        detail += f"  embed spread {args.embed_spread:g}"
    print(
        f"parameters: {count}  width: {config.n_embd}  "
        f"layers: {config.n_layer}  heads: {config.n_head}  vocab: {config.vocab_size}  "
        f"batch: {args.batch_size}  uniform: {math.log(config.vocab_size):.2f}  {detail}"
    )
    if args.embed_spread:
        with torch.no_grad():
            dist0 = float(mean_pairwise_l2(model.model.wte.weight))
        print(
            f"embed spread: coefficient {args.embed_spread:g}  "
            f"init mean distance {dist0:.4f}  "
            f"subtracts {args.embed_spread * dist0:.4f} nats  "
            f"per-row gradient at most {2 * args.embed_spread / config.vocab_size:.3e}  "
            f"logged loss is cross-entropy",
            flush=True,
        )
    logger = TensorBoardLogger(save_dir=run_dir, name="tb", default_hp_metric=False)
    print(f"log: {logger.log_dir}")
    ckpt_dir = run_dir / "checkpoints"
    callbacks = [
        LearningRateMonitor(logging_interval="step"),
        TokenThroughput(),
        PeakMemory(),
        SampleStories(run_dir / "samples", args.sample_tokens, byte_level=byte_level),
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
    if args.early_stop_patience > 0:
        callbacks.append(EarlyStopping(
            monitor="val/loss",
            mode="min",
            patience=args.early_stop_patience,
            min_delta=0.0,
            check_finite=True,
            verbose=True,
        ))
        print(f"early stop: patience {args.early_stop_patience} validations without a lower val loss, or a non-finite val loss")
    use_gpu = torch.cuda.is_available()
    if args.double:
        precision = "64-true"
    elif args.float32 or not use_gpu:
        precision = "32-true"
    else:
        precision = "16-mixed"
    print(f"precision: {precision}")
    trainer = L.Trainer(
        default_root_dir=str(run_dir),
        max_steps=args.steps,
        max_epochs=-1,
        val_check_interval=val_every,
        log_every_n_steps=1 if args.steps < 20 else 10,
        gradient_clip_val=1.0,
        precision=precision,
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
    print(f"log: {logger.log_dir}")


if __name__ == "__main__":
    main()
