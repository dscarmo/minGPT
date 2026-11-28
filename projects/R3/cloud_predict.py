"""CPU next-word view for the width-3 residual.

Serves the embedding page and a prediction that never touches the GPU.
The training job keeps the card. From the repo root:

    uv run --no-sync python projects/R3/cloud_predict.py
"""

from __future__ import annotations

import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from gpt import GPT, GPTConfig

PAGE = Path(
    r"C:\Users\carmo\.cursor\projects\c-Users-carmo-minGPT\canvases\r3-embeddings.html"
)
CKPT = HERE / "runs" / "r3_world_1024_radius_32bit" / "checkpoints" / "best.ckpt"
HOST = "127.0.0.1"
PORT = 8777
WHITESPACE = {9, 10, 13, 32}
MAX_NEW_BYTES = 64


def load_model():
    if torch.cuda.is_available():
        raise SystemExit("CUDA is visible. This server is CPU only, so it is not starting.")
    ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
    hp = ckpt.get("hyper_parameters", {})
    config = GPTConfig(
        n_layer=hp["n_layer"],
        n_head=hp["n_head"],
        n_embd=hp["n_embd"],
        block_size=hp["block_size"],
        mlp_ratio=hp.get("mlp_ratio", 4),
        vocab_size=hp["vocab_size"],
        dropout=0.0,
        mlp_inner=hp.get("mlp_inner"),
        mlp_hidden_layers=hp.get("mlp_hidden_layers", 1),
        mlp_widths=tuple(hp.get("mlp_widths") or ()),
        world_dim=hp.get("world_dim"),
        world_heads=hp.get("world_heads", 16),
        shared_from_world=hp.get("shared_from_world", False),
        residual_norm=hp.get("residual_norm", True),
        token_radius=hp.get("token_radius", False),
    )
    model = GPT(config)
    state = {
        key.removeprefix("model."): value
        for key, value in ckpt["state_dict"].items()
        if key.startswith("model.")
    }
    model.load_state_dict(state)
    model.eval()
    return model, config, ckpt.get("global_step")


def glyph(byte: int) -> str:
    if byte == 32:
        return "space"
    if byte == 10:
        return "newline"
    if byte == 9:
        return "tab"
    if 33 <= byte <= 126:
        return chr(byte)
    return str(byte)


def decode(ids: list[int]) -> str:
    return bytes(ids).decode("utf-8", errors="replace")


class Completer:
    def __init__(self, model: GPT, step):
        self.model = model
        self.step = step
        self.lock = threading.Lock()

    @torch.no_grad()
    def _sample(self, ids: list[int], temperature: float, top_k: int) -> int:
        window = ids[-self.model.block_size :]
        idx = torch.tensor([window], dtype=torch.long)
        logits, _ = self.model(idx)
        scores = logits[0, -1] / temperature
        keep = min(top_k, scores.numel())
        values, _ = torch.topk(scores, keep)
        scores = scores.masked_fill(scores < values[-1], float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        return int(torch.multinomial(probs, num_samples=1))

    @torch.no_grad()
    def _hidden(self, ids: list[int]) -> np.ndarray:
        window = ids[-self.model.block_size :]
        idx = torch.tensor([window], dtype=torch.long)
        captured = {}

        def hook(_module, _inputs, output):
            captured["x"] = output.detach()

        handle = self.model.blocks[-1].register_forward_hook(hook)
        try:
            self.model(idx)
        finally:
            handle.remove()
        hidden = captured["x"]
        if self.model.ln_f is not None:
            hidden = self.model.ln_f(hidden)
        return hidden[0].float().numpy()

    def complete(self, text: str, words: int) -> dict:
        raw = text.encode("utf-8")
        prompt_ids = [byte for byte in raw if byte < 255]
        if not prompt_ids:
            raise ValueError("type a prompt")
        prompt_ids = prompt_ids[-self.model.block_size :]
        words = max(1, min(int(words), 12))
        full = list(prompt_ids)
        # A word is generated letters closed by whitespace. A comma alone does not count.
        had_letter = False
        finished = 0
        with self.lock:
            while finished < words and len(full) - len(prompt_ids) < MAX_NEW_BYTES:
                nxt = self._sample(full, temperature=0.8, top_k=40)
                full.append(nxt)
                if nxt in WHITESPACE:
                    if had_letter:
                        finished += 1
                    had_letter = False
                elif (65 <= nxt <= 90) or (97 <= nxt <= 122):
                    had_letter = True
            hidden = self._hidden(full)
        start = max(0, len(full) - self.model.block_size)
        window = full[start:]
        if hidden.shape[0] != len(window) or hidden.shape[1] != 3:
            raise RuntimeError(f"unexpected residual shape {tuple(hidden.shape)}")
        prompt_n = len(prompt_ids)
        points = []
        for i, byte in enumerate(window):
            absolute = start + i
            new = absolute >= prompt_n
            points.append({
                "p": [round(float(v), 4) for v in hidden[i]],
                "c": "#1d4ed8" if new else "#78716c",
                "t": ("+" if new else "") + glyph(byte),
                "s": 1.3 if new else 1.0,
                "lab": 1 if new or i == len(window) - 1 else 0,
            })
        arr = hidden.astype(np.float64)
        centered = arr - arr.mean(axis=0)
        cov = np.cov(centered, rowvar=False) if len(arr) > 1 else np.eye(3)
        ev = np.sort(np.linalg.eigvalsh(cov))[::-1]
        share = ev / ev.sum()
        channel = np.sqrt((arr * arr).mean(axis=0))
        kept = len(full) - start
        dropped = start
        note = (
            f"Temperature 0.8, top-k 40, stopped after {finished} completed words "
            f"or {MAX_NEW_BYTES} new bytes. "
            f"{kept} bytes are in the window"
            + (f", {dropped} earlier bytes fell outside the context." if dropped else ".")
        )
        return {
            "step": self.step,
            "prompt": decode(prompt_ids),
            "completion": decode(full[prompt_n:]),
            "note": note,
            "set": {
                "id": "last",
                "name": "This continuation",
                "note": note + " Gray is the prompt, blue is the continuation.",
                "var": [round(float(v), 4) for v in share],
                "rms": [round(float(v), 4) for v in channel],
                "points": points,
            },
        }


def make_handler(completer: Completer):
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

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html", "/r3-embeddings.html"):
                self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
                return
            self._json(404, {"error": "not found"})

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            if path != "/api/predict":
                self._json(404, {"error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length) or b"{}")
                payload = completer.complete(body.get("text", ""), int(body.get("words", 6)))
            except Exception as exc:
                self._json(400, {"error": str(exc)})
                return
            self._json(200, payload)

    return Handler


def main():
    print("loading best checkpoint on CPU", flush=True)
    model, config, step = load_model()
    print(
        f"ready step {step}  width {config.n_embd}  vocab {config.vocab_size}  "
        f"residual_norm {config.residual_norm}  radius {config.token_radius}",
        flush=True,
    )
    server = ThreadingHTTPServer((HOST, PORT), make_handler(Completer(model, step)))
    print(f"open http://{HOST}:{PORT}/r3-embeddings.html", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
