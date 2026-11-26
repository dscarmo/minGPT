"""Next-word page for an R3 checkpoint.

From the repo root:

    uv run python projects/R3/predict.py

Then open http://127.0.0.1:8765. The page takes a context (or a random
span of validation stories) and shows the model's next-token distribution.
"""

from __future__ import annotations

import argparse
import json
import random
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch

from data import TOKENIZER_NAME, load_hf_token
from gpt import GPT, GPTConfig

HERE = Path(__file__).resolve().parent
PAGE = (HERE / "predict.html").read_text()


def parse_args():
    p = argparse.ArgumentParser(description="Serve the R3 next-word page")
    p.add_argument("--ckpt", type=Path, default=None, help="Lightning checkpoint; default is the newest runs/*/checkpoints/last.ckpt")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--k", type=int, default=16, help="next tokens shown on the page")
    return p.parse_args()


def find_checkpoint(explicit: Path | None) -> Path | None:
    if explicit is not None:
        if not explicit.exists():
            raise SystemExit(f"checkpoint not found: {explicit}")
        return explicit
    found = list((HERE / "runs").glob("*/checkpoints/last.ckpt"))
    if not found:
        return None
    return max(found, key=lambda path: path.stat().st_mtime)


def load_model(ckpt_path: Path | None):
    step = None
    if ckpt_path is None:
        config = GPTConfig()
        model = GPT(config)
        label = "initialized weights"
    else:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        hp = ckpt.get("hyper_parameters", {})
        config = GPTConfig(
            n_layer=hp.get("n_layer", 3),
            n_head=hp.get("n_head", 3),
            n_embd=hp.get("n_embd", 240),
            block_size=hp.get("block_size", 256),
            mlp_ratio=hp.get("mlp_ratio", 4),
            vocab_size=hp.get("vocab_size", 50257),
            dropout=0.0,
            mlp_inner=hp.get("mlp_inner"),
            mlp_hidden_layers=hp.get("mlp_hidden_layers", 1),
            mlp_widths=tuple(hp.get("mlp_widths") or ()),
            world_dim=hp.get("world_dim"),
            world_heads=hp.get("world_heads", 16),
        )
        model = GPT(config)
        state = {key.removeprefix("model."): value for key, value in ckpt["state_dict"].items() if key.startswith("model.")}
        model.load_state_dict(state)
        step = ckpt.get("global_step")
        label = str(ckpt_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    return model, config, device, step, label


def find_val_bin() -> Path | None:
    bins = list((HERE / "data").glob("val_*.bin"))
    if not bins:
        return None
    return max(bins, key=lambda path: path.stat().st_size)


class Predictor:
    def __init__(self, model: GPT, config: GPTConfig, device: torch.device, tokenizer, tokens: np.memmap | None):
        self.model = model
        self.config = config
        self.device = device
        self.tokenizer = tokenizer
        self.tokens = tokens
        self.lock = threading.Lock()
        self.eos = tokenizer.eos_token_id

    def encode(self, text: str) -> list[int]:
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        if not ids:
            ids = [self.eos]
        return ids[-self.config.block_size :]

    def piece(self, prefix: list[int], token_id: int) -> str:
        before = self.tokenizer.decode(prefix)
        after = self.tokenizer.decode(prefix + [token_id])
        if after.startswith(before):
            return after[len(before) :]
        return self.tokenizer.decode([token_id])

    @torch.no_grad()
    def logits(self, ids: list[int]) -> torch.Tensor:
        idx = torch.tensor([ids], dtype=torch.long, device=self.device)
        with self.lock:
            if self.device.type == "cuda":
                with torch.autocast("cuda", dtype=torch.float16):
                    out, _ = self.model(idx)
            else:
                out, _ = self.model(idx)
        return out[0, -1].float()

    def predict(self, text: str, k: int, gold_id: int | None) -> dict:
        ids = self.encode(text)
        scores = self.logits(ids)
        probs = torch.softmax(scores, dim=-1)
        k = max(1, min(k, probs.numel()))
        values, indices = torch.topk(probs, k)
        predictions = []
        for rank, (prob, token_id) in enumerate(zip(values.tolist(), indices.tolist()), start=1):
            predictions.append({
                "rank": rank,
                "id": int(token_id),
                "text": self.piece(ids, int(token_id)),
                "prob": float(prob),
            })
        gold = None
        if gold_id is not None and 0 <= gold_id < probs.numel():
            gold_prob = float(probs[gold_id])
            gold_rank = int((probs > probs[gold_id]).sum().item()) + 1
            gold = {"id": gold_id, "text": self.piece(ids, gold_id), "prob": gold_prob, "rank": gold_rank}
        return {"predictions": predictions, "gold": gold}

    def random_context(self) -> dict:
        if self.tokens is None or len(self.tokens) < 8:
            raise RuntimeError("no validation token cache in projects/R3/data. Train once, or run with --prepare-only.")
        n = len(self.tokens)
        for _ in range(30):
            length = random.randint(24, min(80, n - 2))
            start = random.randrange(0, n - length - 1)
            ctx = self.tokens[start:start + length].astype(np.int64).tolist()
            if ctx.count(self.eos) > length // 2:
                continue
            gold_id = int(self.tokens[start + length])
            return {"text": self.tokenizer.decode(ctx), "gold": self.piece(ctx, gold_id), "gold_id": gold_id}
        raise RuntimeError("could not draw a context from the validation cache")

    @torch.no_grad()
    def continue_text(self, text: str, n: int, temperature: float, top_k: int) -> dict:
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        started_empty = not ids
        if started_empty:
            ids = [self.eos]
        idx = torch.tensor([ids], dtype=torch.long, device=self.device)
        n = max(1, min(int(n), 200))
        temperature = min(2.0, max(0.05, float(temperature)))
        top_k = max(1, min(int(top_k), self.config.vocab_size))
        with self.lock:
            if self.device.type == "cuda":
                with torch.autocast("cuda", dtype=torch.float16):
                    out = self.model.generate(idx, max_new_tokens=n, temperature=temperature, top_k=top_k)
            else:
                out = self.model.generate(idx, max_new_tokens=n, temperature=temperature, top_k=top_k)
        before = self.tokenizer.decode(ids)
        after = self.tokenizer.decode(out[0].tolist())
        added = after[len(before):] if after.startswith(before) else self.tokenizer.decode(out[0, len(ids):].tolist())
        return {"text": added if started_empty else text + added}


def make_handler(predictor: Predictor, info: dict):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def _send(self, code: int, body: bytes, content_type: str):
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, payload: dict):
            self._send(code, json.dumps(payload).encode(), "application/json")

        def _read(self) -> dict:
            length = int(self.headers.get("Content-Length", "0"))
            if length == 0:
                return {}
            return json.loads(self.rfile.read(length))

        def do_GET(self):
            if self.path.split("?", 1)[0] == "/api/info":
                self._json(200, info)
                return
            if self.path.split("?", 1)[0] in ("/", "/index.html"):
                self._send(200, PAGE.encode(), "text/html; charset=utf-8")
                return
            self._json(404, {"error": "not found"})

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            try:
                body = self._read()
                if path == "/api/predict":
                    gold = body.get("gold_id")
                    payload = predictor.predict(body.get("text", ""), int(body.get("k", 16)), None if gold is None else int(gold))
                elif path == "/api/random":
                    payload = predictor.random_context()
                elif path == "/api/continue":
                    payload = predictor.continue_text(
                        body.get("text", ""),
                        int(body.get("n", 40)),
                        float(body.get("temperature", 0.8)),
                        int(body.get("top_k", 40)),
                    )
                else:
                    self._json(404, {"error": "not found"})
                    return
            except Exception as exc:
                self._json(400, {"error": str(exc)})
                return
            self._json(200, payload)

    return Handler


def main():
    args = parse_args()
    ckpt = find_checkpoint(args.ckpt)
    model, config, device, step, label = load_model(ckpt)
    from transformers import GPT2TokenizerFast

    tokenizer = GPT2TokenizerFast.from_pretrained(TOKENIZER_NAME, token=load_hf_token())
    bin_path = find_val_bin()
    tokens = np.memmap(bin_path, dtype=np.uint16, mode="r") if bin_path is not None else None
    predictor = Predictor(model, config, device, tokenizer, tokens)
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    info = {
        "checkpoint": label,
        "step": step,
        "params": f"{model.num_parameters() / 1e6:.2f}M",
        "device": device_name,
        "block_size": config.block_size,
    }
    server = ThreadingHTTPServer((args.host, args.port), make_handler(predictor, info))
    print(f"checkpoint: {label}" + (f" (step {step})" if step is not None else ""), flush=True)
    print(f"open http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
