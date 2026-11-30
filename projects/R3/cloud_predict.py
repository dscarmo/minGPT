"""CPU view of width-3 embeddings, and a next-token sample that stays off the GPU.

Any checkpoint whose embedding width is 3 can be selected. The page is served
by the same process as the run dashboard, at /embeddings on port 8766:

    uv run python projects/R3/dashboard.py

This module still holds the embedding routes. Running it directly starts that
same server. On the Windows checkout, where the lock's torch wheel is the CPU
build and a local cu130 wheel is installed, launch with `uv run --no-sync`.
"""

from __future__ import annotations

import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import parse_qs, urlparse

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from gpt import GPT, GPTConfig

RUNS = HERE / "runs"
WHITESPACE = {9, 10, 13, 32}
MAX_NEW_BYTES = 64

_lock = threading.Lock()
_loaded: dict | None = None
_cloud_cache: dict[tuple, dict] = {}
_tokenizer = None


def _glyph(index: int) -> str:
    if index == 32:
        return "space"
    if index == 10:
        return "newline"
    if index == 9:
        return "tab"
    if 33 <= index <= 126:
        return chr(index)
    return str(index)


def _tokenizer_gpt2():
    global _tokenizer
    if _tokenizer is None:
        from transformers import GPT2TokenizerFast

        _tokenizer = GPT2TokenizerFast.from_pretrained("openai-community/gpt2", local_files_only=True)
    return _tokenizer


def _hparams(run_dir: Path) -> dict:
    files = []
    tb = run_dir / "tb"
    if tb.exists():
        files.extend(tb.rglob("hparams.yaml"))
    dvclive = run_dir / "dvclive" / "params.yaml"
    if dvclive.exists():
        files.append(dvclive)
    merged: dict = {}
    for path in files:
        loaded = yaml.safe_load(path.read_text()) or {}
        if isinstance(loaded, dict):
            merged.update(loaded)
    return merged


def list_runs() -> list[dict]:
    found = []
    if not RUNS.exists():
        return found
    for run_dir in sorted(path for path in RUNS.iterdir() if path.is_dir()):
        params = _hparams(run_dir)
        if params.get("n_embd") != 3:
            continue
        choices = [name for name in ("best", "last") if (run_dir / "checkpoints" / f"{name}.ckpt").exists()]
        if not choices:
            continue
        found.append({
            "name": run_dir.name,
            "vocab": params.get("vocab_size"),
            "world": params.get("world_dim"),
            "checkpoints": choices,
        })
    return found


def _checkpoint_path(run: str, which: str) -> Path:
    if "/" in run or run in (".", "..") or which not in ("best", "last"):
        raise ValueError("unknown run or checkpoint")
    path = RUNS / run / "checkpoints" / f"{which}.ckpt"
    if not path.is_file():
        raise ValueError(f"no checkpoint for {run} {which}")
    return path


def _config_from(hp: dict) -> GPTConfig:
    width = int(hp.get("n_embd") or 0)
    if width <= 0:
        raise ValueError(f"embedding width is {width}")
    return GPTConfig(
        n_layer=hp["n_layer"],
        n_head=hp["n_head"],
        n_embd=width,
        block_size=hp["block_size"],
        mlp_ratio=hp.get("mlp_ratio", 4),
        vocab_size=hp["vocab_size"],
        dropout=0.0,
        mlp_inner=hp.get("mlp_inner"),
        mlp_hidden_layers=hp.get("mlp_hidden_layers", 1),
        mlp_widths=tuple(hp.get("mlp_widths") or ()),
        world_dim=hp.get("world_dim"),
        world_heads=hp.get("world_heads", 16),
        shared_from_world=bool(hp.get("shared_from_world", False)),
        residual_norm=bool(hp.get("residual_norm", True)),
        token_radius=bool(hp.get("token_radius", False)),
    )


def _load_checkpoint(run: str, which: str):
    global _loaded
    path = _checkpoint_path(run, which)
    stamp = path.stat().st_mtime_ns
    with _lock:
        if _loaded and _loaded["key"] == (run, which, stamp):
            return _loaded
    if torch.cuda.is_available():
        raise RuntimeError("CUDA is visible. This server is CPU only, so it is not loading weights.")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    hp = checkpoint.get("hyper_parameters") or {}
    config = _config_from(hp)
    model = GPT(config)
    state = {
        key.removeprefix("model."): value
        for key, value in checkpoint["state_dict"].items()
        if key.startswith("model.")
    }
    model.load_state_dict(state)
    model.eval()
    loaded = {
        "key": (run, which, stamp),
        "model": model,
        "config": config,
        "step": checkpoint.get("global_step"),
        "run": run,
        "which": which,
    }
    with _lock:
        _loaded = loaded
    return loaded


_GREEDY_PROMPT = "Once upon a time"
_GREEDY_TOKENS = 80
_greedy_lock = threading.Lock()


def _cached_greedy(path: Path, stamp: int, tokens: int) -> dict | None:
    if not path.is_file():
        return None
    try:
        saved = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    if saved.get("mtime_ns") != stamp or saved.get("tokens") != tokens:
        return None
    payload = saved.get("payload")
    return payload if isinstance(payload, dict) else None


def greedy_sample(run: str, which: str, tokens: int = _GREEDY_TOKENS) -> dict:
    """Argmax continuation of the saved checkpoint.

    Temperature 0 takes the most likely token at every step. The training
    samples are a different draw: temperature 0.8, top-k 40.
    """
    ckpt = _checkpoint_path(run, which)
    stamp = ckpt.stat().st_mtime_ns
    cache = ckpt.parents[1] / "greedy" / f"{which}.json"
    cached = _cached_greedy(cache, stamp, tokens)
    if cached is not None:
        return cached
    with _greedy_lock:
        cached = _cached_greedy(cache, stamp, tokens)
        if cached is not None:
            return cached
        if torch.cuda.is_available():
            raise RuntimeError("CUDA is visible. Greedy decode stays on CPU so it does not load weights onto the GPU.")
        checkpoint = torch.load(ckpt, map_location="cpu", weights_only=False)
        hp = checkpoint.get("hyper_parameters") or {}
        config = _config_from(hp)
        model = GPT(config)
        state = {
            key.removeprefix("model."): value
            for key, value in checkpoint["state_dict"].items()
            if key.startswith("model.")
        }
        model.load_state_dict(state)
        model.eval()
        broken = next((name for name, value in model.named_parameters() if not torch.isfinite(value).all()), None)
        if broken is not None:
            raise RuntimeError(f"checkpoint weights are not finite ({broken})")
        vocab = int(config.vocab_size)
        if vocab == 255:
            ids = list(_GREEDY_PROMPT.encode("utf-8"))
        else:
            ids = _tokenizer_gpt2().encode(_GREEDY_PROMPT)
        idx = torch.tensor([ids], dtype=torch.long)
        out = model.generate(idx, max_new_tokens=tokens, temperature=0, top_k=None)
        row = [int(token) for token in out[0].tolist()]
        text = bytes(row).decode("utf-8", errors="replace") if vocab == 255 else _tokenizer_gpt2().decode(row)
        payload = {
            "run": run,
            "which": which,
            "step": checkpoint.get("global_step"),
            "tokens": tokens,
            "temperature": 0,
            "text": text,
        }
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps({"mtime_ns": stamp, "tokens": tokens, "payload": payload}))
        return payload


def _labels(vocab: int, count: int, table: str) -> list[str]:
    if table == "wpe":
        return [f"position {index}" for index in range(count)]
    if vocab == 255:
        return [_glyph(index) for index in range(count)]
    if vocab == 50257:
        tokenizer = _tokenizer_gpt2()
        return [tokenizer.decode([index]).replace("\n", "\\n") or str(index) for index in range(count)]
    return [str(index) for index in range(count)]


def load_cloud(run: str, which: str, table: str) -> dict:
    if table not in ("wte", "wpe"):
        raise ValueError("table must be wte or wpe")
    path = _checkpoint_path(run, which)
    key = (run, which, table, path.stat().st_mtime_ns)
    with _lock:
        cached = _cloud_cache.get(key)
        if cached is not None:
            return cached
    loaded = _load_checkpoint(run, which)
    weight = getattr(loaded["model"], table).weight.detach().float().cpu()
    if weight.ndim != 2 or weight.shape[1] != 3:
        raise ValueError(f"{table} has shape {tuple(weight.shape)}")
    vocab = int(loaded["config"].vocab_size)
    coords = [[round(float(value), 4) for value in row] for row in weight.tolist()]
    rms = [round(float(value), 4) for value in weight.pow(2).mean(dim=0).sqrt().tolist()]
    payload = {
        "run": run,
        "checkpoint": which,
        "table": table,
        "step": loaded["step"],
        "vocab": vocab,
        "count": int(weight.shape[0]),
        "rms": rms,
        "labels": _labels(vocab, int(weight.shape[0]), table),
        "points": coords,
        "kind": "embedding",
    }
    with _lock:
        _cloud_cache.clear()
        _cloud_cache[key] = payload
    return payload


class Completer:
    def __init__(self, loaded: dict):
        self.model: GPT = loaded["model"]
        self.step = loaded["step"]
        self.run = loaded["run"]
        self.which = loaded["which"]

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
    def _hidden(self, ids: list[int]) -> torch.Tensor:
        window = ids[-self.model.block_size :]
        idx = torch.tensor([window], dtype=torch.long)
        captured: dict[str, torch.Tensor] = {}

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
        return hidden[0].float()

    def _extend(self, prompt_ids: list[int], words: int) -> tuple[list[int], str]:
        full = list(prompt_ids)
        vocab = self.model.config.vocab_size if hasattr(self.model, "config") else self.model.wte.num_embeddings
        if vocab == 255:
            words = max(1, min(int(words), 12))
            had_letter = False
            finished = 0
            while finished < words and len(full) - len(prompt_ids) < MAX_NEW_BYTES:
                nxt = self._sample(full, 0.8, 40)
                full.append(nxt)
                if nxt in WHITESPACE:
                    if had_letter:
                        finished += 1
                    had_letter = False
                elif (65 <= nxt <= 90) or (97 <= nxt <= 122):
                    had_letter = True
            note = f"Byte model. Stopped after {finished} completed words or {MAX_NEW_BYTES} new bytes."
            return full, note
        count = max(1, min(int(words), 40))
        for _ in range(count):
            full.append(self._sample(full, 0.8, 40))
        note = f"Word-piece model. Drew {count} new tokens at temperature 0.8, top-k 40."
        return full, note

    def complete(self, text: str, words: int) -> dict:
        vocab = self.model.wte.num_embeddings
        if vocab == 255:
            prompt_ids = [byte for byte in text.encode("utf-8") if byte < 255]
            decode = lambda ids: bytes(ids).decode("utf-8", errors="replace")
            label = _glyph
        else:
            prompt_ids = _tokenizer_gpt2().encode(text)
            decode = lambda ids: _tokenizer_gpt2().decode(ids)
            label = lambda index: _tokenizer_gpt2().decode([index]).replace("\n", "\\n") or str(index)
        if not prompt_ids:
            raise ValueError("type a prompt")
        prompt_ids = prompt_ids[-self.model.block_size :]
        with _lock:
            full, note = self._extend(prompt_ids, words)
            hidden = self._hidden(full)
        start = max(0, len(full) - self.model.block_size)
        window = full[start:]
        if hidden.shape[0] != len(window) or hidden.shape[1] != 3:
            raise RuntimeError(f"unexpected residual shape {tuple(hidden.shape)}")
        prompt_n = len(prompt_ids)
        points = []
        labels = []
        for index, token in enumerate(window):
            absolute = start + index
            new = absolute >= prompt_n
            points.append([round(float(value), 4) for value in hidden[index]])
            labels.append(("+" if new else "") + label(token))
        centered = hidden - hidden.mean(dim=0)
        if hidden.shape[0] > 1:
            cov = centered.T @ centered / (hidden.shape[0] - 1)
            share = torch.linalg.eigvalsh(cov).flip(0)
            share = (share / share.sum()).tolist()
        else:
            share = [1.0, 0.0, 0.0]
        rms = hidden.pow(2).mean(dim=0).sqrt().tolist()
        return {
            "run": self.run,
            "checkpoint": self.which,
            "step": self.step,
            "vocab": vocab,
            "prompt": decode(prompt_ids),
            "completion": decode(full[prompt_n:]),
            "note": note,
            "kind": "hidden",
            "count": len(points),
            "rms": [round(float(value), 4) for value in rms],
            "var": [round(float(value), 4) for value in share],
            "labels": labels,
            "points": points,
        }


PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>R3 embeddings</title>
<style>
  :root { color-scheme: light; --ink: #1c1917; --muted: #57534e; --paper: #f4f1ea; --line: #e4ddd2; }
  * { box-sizing: border-box; }
  body { margin: 0; font: 15px/1.45 ui-sans-serif, system-ui, sans-serif; color: var(--ink); background: var(--paper); }
  main { max-width: 1100px; margin: 0 auto; padding: 20px; }
  h1 { font-size: 22px; margin: 0 0 6px; }
  p { margin: 0 0 12px; color: var(--muted); }
  .row { display: flex; flex-wrap: wrap; gap: 10px; align-items: end; margin-bottom: 10px; }
  label { display: grid; gap: 4px; font-size: 13px; color: var(--muted); }
  input, select, button, a.nav { font: inherit; color: var(--ink); background: white; border: 1px solid var(--line); padding: 6px 8px; text-decoration: none; }
  #stage { position: relative; height: 680px; background: white; border: 1px solid var(--line); }
  canvas { width: 100%; height: 100%; display: block; }
  #hover { position: absolute; pointer-events: none; background: white; border: 1px solid var(--line); padding: 4px 6px; font-size: 12px; display: none; }
  #completion { white-space: pre-wrap; }
</style>
</head>
<body>
<main>
  <h1>R3 embeddings</h1>
  <p>Token and position rows from any checkpoint whose embedding width is 3. Prediction stays on CPU. Drag to orbit, scroll to zoom, right-drag to pan. <a href="/">Runs</a> are on this same server.</p>
  <div class="row">
    <a class="nav" href="/">Runs</a>
    <label>run <select id="run"></select></label>
    <label>checkpoint <select id="which"><option>best</option><option>last</option></select></label>
    <label>table <select id="table"><option value="wte">token embeddings</option><option value="wpe">position embeddings</option></select></label>
    <button id="load" type="button">Load</button>
  </div>
  <div class="row">
    <label>prompt <input id="prompt" value="Once upon a time" size="40"></label>
    <label>words <input id="words" type="number" min="1" max="40" value="6"></label>
    <button id="predict" type="button">Predict on CPU</button>
  </div>
  <p id="readout">Loading the run list.</p>
  <p id="completion"></p>
  <div id="stage">
    <canvas id="view"></canvas>
    <div id="hover"></div>
  </div>
</main>
<script>
const canvas = document.getElementById("view");
const ctx = canvas.getContext("2d");
const hover = document.getElementById("hover");
let cloud = null;
let yaw = 0.6, pitch = 0.35, dist = 4, target = [0, 0, 0];
let drag = null;

function project(p, w, h) {
  const cp = Math.cos(pitch), sp = Math.sin(pitch);
  const cy = Math.cos(yaw), sy = Math.sin(yaw);
  const eye = [target[0] + dist * cp * sy, target[1] + dist * sp, target[2] + dist * cp * cy];
  let x = p[0] - eye[0], y = p[1] - eye[1], z = p[2] - eye[2];
  const fx = target[0] - eye[0], fy = target[1] - eye[1], fz = target[2] - eye[2];
  const fl = Math.hypot(fx, fy, fz) || 1;
  const f0 = fx / fl, f1 = fy / fl, f2 = fz / fl;
  const rx = f2, rz = -f0;
  const rl = Math.hypot(rx, rz) || 1;
  const r0 = rx / rl, r2 = rz / rl;
  const u0 = f1 * r2, u1 = r0 * f2 - r2 * f0, u2 = -f1 * r0;
  const camX = x * r0 + z * r2;
  const camY = x * u0 + y * u1 + z * u2;
  const camZ = x * f0 + y * f1 + z * f2;
  if (camZ < 0.05) return null;
  const f = 1 / Math.tan(35 * Math.PI / 360);
  const s = Math.min(w, h) * 0.5 * f / camZ;
  return [w / 2 + camX * s, h / 2 - camY * s, camZ];
}

function frame() {
  const pts = cloud.points;
  target = [0, 0, 0];
  for (const p of pts) { target[0] += p[0]; target[1] += p[1]; target[2] += p[2]; }
  target = target.map((v) => v / Math.max(pts.length, 1));
  let radius = 1e-3;
  for (const p of pts) radius = Math.max(radius, Math.hypot(p[0] - target[0], p[1] - target[1], p[2] - target[2]));
  dist = Math.max(radius / Math.sin(35 * Math.PI / 360) * 1.2, 0.05);
  yaw = 0.6; pitch = 0.35;
}

function draw() {
  const dpr = Math.min(devicePixelRatio || 1, 2);
  const w = canvas.clientWidth, h = canvas.clientHeight;
  canvas.width = Math.max(1, Math.round(w * dpr));
  canvas.height = Math.max(1, Math.round(h * dpr));
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  if (!cloud) { requestAnimationFrame(draw); return; }
  let reach = 1e-3;
  for (const p of cloud.points) reach = Math.max(reach, Math.abs(p[0]), Math.abs(p[1]), Math.abs(p[2]));
  const axes = [[1, 0, 0, "#c2413a"], [0, 1, 0, "#227a52"], [0, 0, 1, "#335ea8"]];
  for (const [x, y, z, color] of axes) {
    const a = project([-x * reach, -y * reach, -z * reach], w, h);
    const b = project([x * reach, y * reach, z * reach], w, h);
    if (!a || !b) continue;
    ctx.strokeStyle = color;
    ctx.beginPath();
    ctx.moveTo(a[0], a[1]);
    ctx.lineTo(b[0], b[1]);
    ctx.stroke();
  }
  const drawn = [];
  for (let i = 0; i < cloud.points.length; i++) {
    const q = project(cloud.points[i], w, h);
    if (q) drawn.push([q[2], q[0], q[1], i]);
  }
  drawn.sort((a, b) => b[0] - a[0]);
  const radius = cloud.points.length > 4000 ? 1.4 : 3.2;
  for (const item of drawn) {
    const label = cloud.labels[item[3]] || "";
    ctx.fillStyle = label.startsWith("+") ? "#1d4ed8" : "#44403c";
    ctx.beginPath();
    ctx.arc(item[1], item[2], radius, 0, Math.PI * 2);
    ctx.fill();
  }
  requestAnimationFrame(draw);
}

canvas.addEventListener("pointerdown", (event) => {
  drag = { x: event.clientX, y: event.clientY, yaw, pitch, target: target.slice(), button: event.button, shift: event.shiftKey };
  canvas.setPointerCapture(event.pointerId);
});
canvas.addEventListener("pointerup", () => { drag = null; });
canvas.addEventListener("pointermove", (event) => {
  if (drag) {
    const dx = event.clientX - drag.x, dy = event.clientY - drag.y;
    if (drag.button === 2 || drag.shift) {
      const scale = dist / Math.max(canvas.clientHeight, 1);
      target = [drag.target[0] - dx * scale, drag.target[1] + dy * scale, drag.target[2]];
    } else {
      yaw = drag.yaw + dx * 0.008;
      pitch = Math.max(-1.2, Math.min(1.2, drag.pitch + dy * 0.008));
    }
  }
  if (!cloud) return;
  const rect = canvas.getBoundingClientRect();
  const x = event.clientX - rect.left, y = event.clientY - rect.top;
  let best = null;
  const step = cloud.points.length > 8000 ? 4 : 1;
  for (let i = 0; i < cloud.points.length; i += step) {
    const q = project(cloud.points[i], rect.width, rect.height);
    if (!q) continue;
    const d = Math.hypot(q[0] - x, q[1] - y);
    if (d < 14 && (!best || d < best.d)) best = { d, i, q };
  }
  if (!best) { hover.style.display = "none"; return; }
  const p = cloud.points[best.i];
  hover.style.display = "block";
  hover.style.left = best.q[0] + 10 + "px";
  hover.style.top = best.q[1] + 10 + "px";
  hover.textContent = cloud.labels[best.i] + "  length " + Math.hypot(p[0], p[1], p[2]).toFixed(3);
});
canvas.addEventListener("wheel", (event) => {
  event.preventDefault();
  dist *= event.deltaY > 0 ? 1.1 : 0.9;
}, { passive: false });
canvas.addEventListener("contextmenu", (event) => event.preventDefault());

function show(payload) {
  cloud = payload;
  frame();
  const kind = payload.kind === "hidden" ? "last-layer rows" : (payload.table === "wpe" ? "position rows" : "token rows");
  document.getElementById("readout").textContent =
    payload.run + " " + payload.checkpoint + ", step " + payload.step + ", " + payload.count + " " + kind +
    ". Channel RMS " + payload.rms.map((v) => Number(v).toFixed(3)).join(" / ") + ".";
}

async function refreshRuns() {
  const response = await fetch("/api/runs");
  const runs = await response.json();
  const select = document.getElementById("run");
  select.replaceChildren();
  for (const run of runs) {
    const option = document.createElement("option");
    option.value = run.name;
    option.textContent = run.name;
    select.appendChild(option);
  }
  if (runs.some((run) => run.name === "r3")) select.value = "r3";
}

async function loadCloud() {
  const run = document.getElementById("run").value;
  const which = document.getElementById("which").value;
  const table = document.getElementById("table").value;
  document.getElementById("readout").textContent = "Reading " + run + " " + which + " on CPU.";
  document.getElementById("completion").textContent = "";
  const response = await fetch("/api/cloud?run=" + encodeURIComponent(run) + "&which=" + which + "&table=" + table);
  const payload = await response.json();
  if (!response.ok) {
    document.getElementById("readout").textContent = payload.error || "Could not read that checkpoint.";
    return;
  }
  show(payload);
}

async function predict() {
  const body = {
    run: document.getElementById("run").value,
    which: document.getElementById("which").value,
    text: document.getElementById("prompt").value,
    words: Number(document.getElementById("words").value || 6)
  };
  document.getElementById("readout").textContent = "Predicting on CPU.";
  const response = await fetch("/api/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const payload = await response.json();
  if (!response.ok) {
    document.getElementById("readout").textContent = payload.error || "Prediction failed.";
    return;
  }
  document.getElementById("completion").textContent = payload.prompt + payload.completion;
  show(payload);
}

document.getElementById("load").addEventListener("click", loadCloud);
document.getElementById("run").addEventListener("change", loadCloud);
document.getElementById("which").addEventListener("change", loadCloud);
document.getElementById("table").addEventListener("change", loadCloud);
document.getElementById("predict").addEventListener("click", predict);
refreshRuns().then(loadCloud);
requestAnimationFrame(draw);
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        print(f"{self.address_string()} {fmt % args}", flush=True)

    def _send(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, payload: dict) -> None:
        self._send(code, json.dumps(payload).encode(), "application/json")

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path in ("/embeddings", "/r3-embeddings.html"):
            self._send(200, PAGE.encode(), "text/html; charset=utf-8")
            return
        if parsed.path == "/api/runs":
            self._json(200, list_runs())
            return
        if parsed.path == "/api/cloud":
            query = parse_qs(parsed.query)
            try:
                payload = load_cloud(
                    query.get("run", ["r3"])[0],
                    query.get("which", ["best"])[0],
                    query.get("table", ["wte"])[0],
                )
            except Exception as exc:
                self._json(400, {"error": str(exc)})
                return
            self._json(200, payload)
            return
        self._json(404, {"error": "not found"})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/api/predict":
            self._json(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length) or b"{}")
            loaded = _load_checkpoint(body.get("run", "r3"), body.get("which", "best"))
            payload = Completer(loaded).complete(body.get("text", ""), int(body.get("words", 6)))
        except Exception as exc:
            self._json(400, {"error": str(exc)})
            return
        self._json(200, payload)


def main() -> None:
    from dashboard import main as serve

    serve()


if __name__ == "__main__":
    main()
