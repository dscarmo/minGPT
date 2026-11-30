"""One server for the run dashboard and the width-3 embeddings.

From the repo root:

    ./projects/R3/serve.sh

Runs are at / and embeddings at /embeddings, both on port 8766. Training
writes TensorBoard event files. This process only reads them. The TensorBoard
web UI is not started. Older runs that only have DVC Live TSVs are read from
those files, with the logged step shifted by +1 so it matches the sample
filenames (500, 1000, … instead of 499, 999, …).
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import yaml

from cloud_predict import Handler as CloudHandler, greedy_sample

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
PAGE = HERE / "dashboard.html"
UNIFORM = math.log(50257)

COLORS = {
    "baseline": "#1e3a5f",
    "r3": "#0f6e56",
    "r3_14M": "#9a3412",
    "r3255": "#5b21b6",
    "r3_world_1024_vocab_255": "#0369a1",
    "r3_world_1024_vocab_255_64bit": "#0e7490",
    "r3_world_1024_radius_64bit": "#9f1239",
    "r3_world_1024_radius_32bit": "#1d4ed8",
    "baseline_100k": "#1e3a5f",
    "r3_world_1024_nonorm_32bit": "#b45309",
    "r3_world_1024_gpt2_32bit_nonorm": "#0f766e",
    "r3_world_1024_gpt2_32bit_nonorm_spread": "#7c3aed",
    "smoke": "#a8a29e",
}
FALLBACK_COLORS = ("#3f4a3c", "#7c4a2d", "#44403c")
ORDER = {
    "baseline": 0,
    "r3": 1,
    "r3_14M": 2,
    "r3255": 3,
    "r3_world_1024_vocab_255": 4,
    "r3_world_1024_vocab_255_64bit": 5,
    "r3_world_1024_radius_64bit": 6,
    "r3_world_1024_radius_32bit": 7,
    "baseline_100k": 8,
    "r3_world_1024_nonorm_32bit": 9,
    "r3_world_1024_gpt2_32bit_nonorm": 10,
    "r3_world_1024_gpt2_32bit_nonorm_spread": 11,
}


def _finite(rows: list[list]) -> list[tuple[int, float]]:
    return [(step, value) for step, value in rows if value is not None]


def _bucket_mean(rows: list[tuple[int, float | None]], width: int = 500) -> list[tuple[int, float | None]]:
    """Mean of each window. A NaN ends the line at the step it was logged."""
    groups: dict[int, list[tuple[int, float | None]]] = {}
    for step, value in rows:
        groups.setdefault((step // width) * width, []).append((step, value))
    reduced: list[tuple[int, float | None, int]] = []
    for start in sorted(groups):
        finite = [(step, value) for step, value in groups[start] if value is not None]
        missing = [step for step, value in groups[start] if value is None]
        if finite:
            center = round(sum(step for step, _ in finite) / len(finite))
            mean = sum(value for _, value in finite) / len(finite)
            # A short tail is one logged step, not a new trend. Fold it back.
            if reduced and len(finite) < 10 and reduced[-1][1] is not None:
                prev_step, prev_mean, prev_count = reduced[-1]
                total = prev_count + len(finite)
                mixed = (prev_mean * prev_count + mean * len(finite)) / total
                reduced[-1] = (center, mixed, total)
            else:
                reduced.append((center, mean, len(finite)))
        if missing:
            reduced.append((missing[0], None, 0))
    return [(step, value) for step, value, _ in reduced]


def _pack(rows: list[tuple[int, float | None]], digits: int) -> list[list]:
    packed = []
    for step, value in rows:
        if value is None:
            packed.append([step, None])
        else:
            packed.append([step, round(value, digits)])
    return packed


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def _canonical(tag: str) -> str | None:
    name = tag.strip("/")
    if name in ("val/loss", "val/loss_epoch") or name.endswith("val/loss") or name.endswith("val/loss_epoch"):
        return "val_loss"
    if name in ("train/loss", "train/loss_step") or name.endswith("train/loss") or name.endswith("train/loss_step"):
        return "train_loss"
    if "tokens_per_s" in name:
        return "tokens_per_s"
    if name in ("train/embed_distance", "train/embed_distance_step") or name.endswith("train/embed_distance"):
        return "embed_distance"
    if name in ("train/spread_loss", "train/spread_loss_step") or name.endswith("train/spread_loss"):
        return "spread_loss"
    if name in ("train/embed_spread", "train/embed_spread_step") or name.endswith("train/embed_spread"):
        return "embed_spread"
    if name.endswith("lr-AdamW/pg1") or name.endswith("/pg1"):
        return "lr"
    return None


def _read_tsv(path: Path, shift: int) -> list[tuple[int, float | None]]:
    rows = []
    for line in path.read_text().splitlines()[1:]:
        step_text, value_text = line.split("\t")
        step = int(float(step_text)) + shift
        if value_text.lower() == "nan":
            value = None
        else:
            value = float(value_text)
            if not math.isfinite(value):
                value = None
        rows.append((step, value))
    return rows


def _read_dvclive(directory: Path) -> dict[str, list[tuple[int, float | None]]] | None:
    plots = directory / "plots" / "metrics"
    val = plots / "val" / "loss.tsv"
    if not val.exists():
        return None
    # DVC Live stored global_step one short of the checkpoint index.
    shift = 1
    series = {"val_loss": _read_tsv(val, shift)}
    mapping = {
        "train_loss": plots / "train" / "loss.tsv",
        "tokens_per_s": plots / "train" / "tokens_per_s.tsv",
        "lr": plots / "lr-AdamW" / "pg1.tsv",
    }
    for key, path in mapping.items():
        if path.exists():
            series[key] = _read_tsv(path, shift)
    return series


def _read_tensorboard(directory: Path) -> dict[str, list[tuple[int, float | None]]] | None:
    if not directory.exists():
        return None
    event_dirs = {path.parent for path in directory.rglob("events.out.tfevents.*")}
    if not event_dirs:
        return None
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except ImportError:
        return None
    merged: dict[str, dict[int, float | None]] = {}
    for event_dir in sorted(event_dirs):
        accumulator = EventAccumulator(str(event_dir), size_guidance={"scalars": 0})
        accumulator.Reload()
        for tag in accumulator.Tags().get("scalars", []):
            key = _canonical(tag)
            if key is None:
                continue
            bucket = merged.setdefault(key, {})
            for event in accumulator.Scalars(tag):
                value = float(event.value)
                bucket[int(event.step)] = value if math.isfinite(value) else None
    if not merged:
        return None
    return {key: sorted(bucket.items()) for key, bucket in merged.items()}


def _last_step(series: dict[str, list] | None) -> int:
    if not series:
        return -1
    steps = [rows[-1][0] for rows in series.values() if rows]
    return max(steps) if steps else -1


def _read_log(path: Path) -> tuple[dict[str, str], dict[str, int]]:
    descriptions: dict[str, str] = {}
    durations: dict[str, int] = {}
    if not path.exists():
        return descriptions, durations
    events: list[tuple[str | None, datetime]] = []
    for line in path.read_text(errors="replace").splitlines():
        if not line.startswith("=== ") or "steps=" not in line and "finished" not in line:
            if line.startswith("parameters:") and events and events[-1][0]:
                descriptions[events[-1][0]] = " ".join(line.removeprefix("parameters:").split())
            continue
        stamp = datetime.fromisoformat(line.split()[1])
        if "finished" in line:
            events.append((None, stamp))
        elif "--run-name " in line:
            name = line.split("--run-name", 1)[1].strip().split()[0]
            events.append((name, stamp))
    for index, (name, stamp) in enumerate(events):
        if name and index + 1 < len(events):
            durations[name] = int((events[index + 1][1] - stamp).total_seconds())
    return descriptions, durations


def _params(run_dir: Path) -> dict:
    files = []
    dvclive = run_dir / "dvclive" / "params.yaml"
    if dvclive.exists():
        files.append(dvclive)
    tb = run_dir / "tb"
    if tb.exists():
        files.extend(sorted(tb.rglob("hparams.yaml")))
    merged: dict = {}
    for path in files:
        loaded = yaml.safe_load(path.read_text()) or {}
        if isinstance(loaded, dict):
            merged.update(loaded)
    return merged


def _describe(params: dict, logged: str | None) -> str:
    if logged:
        return logged
    if not params:
        return ""
    count = params.get("n_params")
    if isinstance(count, (int, float)) and count >= 1_000_000:
        prefix = f"{count / 1e6:.2f}M  "
    elif isinstance(count, (int, float)):
        prefix = f"{int(count):,}  "
    else:
        prefix = ""
    width = params.get("n_embd")
    layers = params.get("n_layer")
    heads = params.get("n_head")
    world = params.get("world_dim")
    batch = params.get("batch_size")
    vocab = params.get("vocab_size")
    extra = ""
    if batch:
        extra += f"batch: {batch}  "
    if isinstance(vocab, int) and vocab != 50257:
        extra += f"vocab: {vocab}  "
    spread = params.get("embed_spread")
    if spread:
        extra += f"embed spread: {spread:g}  "
    if world:
        back = "shared" if params.get("shared_from_world") else "private"
        return (
            f"{prefix}{extra}width: {width}  layers: {layers}  heads: {heads}  "
            f"inner attn {world}/{params.get('world_heads')} heads  "
            f"shared {width} -> {world}, {back} {world} -> {width}"
        )
    return (
        f"{prefix}{extra}width: {width}  layers: {layers}  heads: {heads}  "
        f"mlp: {width} -> {params.get('mlp_inner')} -> {width}"
    )


def _samples(directory: Path, marks: list[tuple[int | None, str]]) -> list[dict]:
    files: dict[int, Path] = {}
    if directory.exists():
        for path in directory.glob("step_*.txt"):
            try:
                files[int(path.stem.split("_")[1])] = path
            except ValueError:
                continue
    chosen = []
    used = set()
    for step, label in marks:
        if step is None or not files:
            continue
        nearest = min(files, key=lambda item: abs(item - step))
        if abs(nearest - step) > 20 or nearest in used:
            continue
        used.add(nearest)
        chosen.append({
            "step": nearest,
            "label": label,
            "text": files[nearest].read_text(errors="replace").strip(),
        })
    return chosen


def _early(rows: list[tuple[int, float | None]], count: int = 3) -> list[tuple[int, float]]:
    found = []
    for step, value in rows:
        if value is None:
            break
        found.append((step, value))
        if len(found) == count:
            break
    return found


def _summary(name: str, val_rows: list, nan_step: int | None, best: float | None, best_step: int | None,
             final: float | None, last_finite: tuple[int, float] | None, peers: dict[str, list],
             uniform: float) -> str:
    def loss(value: float) -> str:
        return f"{value:.2f}"

    if nan_step is not None:
        partner = None
        mine = _early(val_rows)
        for other, rows in peers.items():
            if other == name:
                continue
            theirs = _early(rows)
            if len(mine) >= 2 and len(theirs) >= len(mine):
                if all(abs(a[1] - b[1]) < 0.15 and a[0] == b[0] for a, b in zip(mine, theirs)):
                    partner = other
                    break
        last = ""
        if last_finite is not None:
            last = f" Last finite validation was {loss(last_finite[1])} at step {last_finite[0]:,}."
        if partner:
            return f"{name} matched {partner} on the early checks, then the loss became NaN at step {nan_step:,}.{last}"
        return f"{name} loss became NaN at step {nan_step:,}.{last}"
    if best is None or final is None or best_step is None:
        return f"{name} has no validation loss."
    if best < uniform <= final:
        return (
            f"{name} reached {loss(best)} at step {best_step:,}, then climbed through "
            f"the uniform loss ({loss(uniform)}) and finished at {loss(final)}."
        )
    if final < uniform:
        return (
            f"{name} reached {loss(best)} at step {best_step:,} and finished at {loss(final)}, "
            f"still under the uniform loss ({loss(uniform)})."
        )
    return f"{name} finished at {loss(final)}."


def _one(run_dir: Path, logged: str | None, duration: int | None) -> dict | None:
    tb = _read_tensorboard(run_dir / "tb")
    dvc = _read_dvclive(run_dir / "dvclive")
    if _last_step(tb) >= _last_step(dvc):
        source, series = "tensorboard", tb
    else:
        source, series = "dvclive", dvc
    if not series:
        return None
    val_rows = series.get("val_loss", [])
    train_rows = series.get("train_loss", [])
    finite_val = _finite(val_rows)
    nan_candidates = [step for step, value in val_rows + train_rows if value is None]
    nan_step = min(nan_candidates) if nan_candidates else None
    best_step = best = final = final_step = None
    last_finite = finite_val[-1] if finite_val else None
    if finite_val:
        best_step, best = min(finite_val, key=lambda item: item[1])
    if val_rows:
        final_step, final = val_rows[-1]
    dist_rows = series.get("embed_distance", [])
    spread_rows = series.get("spread_loss", [])
    weight_rows = [value for _, value in series.get("embed_spread", []) if value is not None]
    logged_weight = weight_rows[-1] if weight_rows else None
    speed_rows = series.get("tokens_per_s", [])
    speed_values = [value for step, value in speed_rows if value is not None and step >= 1000]
    if not speed_values:
        speed_values = [value for _, value in speed_rows if value is not None]
    max_step = _last_step(series)
    params = _params(run_dir)
    vocab = params.get("vocab_size") or 50257
    uniform = math.log(int(vocab))
    weight = logged_weight if logged_weight is not None else params.get("embed_spread")
    return {
        "name": run_dir.name,
        "source": source,
        "description": _describe(params, logged),
        "uniform_loss": uniform,
        "embed_spread": None if weight is None else round(float(weight), 4),
        "default_on": max_step >= 1000,
        "duration_s": duration,
        "tokens_per_s": None if not speed_values else round(_median(speed_values)),
        "best_val": None if best is None else round(best, 4),
        "best_step": best_step,
        "final_val": None if final is None else round(final, 4),
        "final_step": final_step,
        "nan_step": nan_step,
        "last_finite_val": None if last_finite is None else round(last_finite[1], 4),
        "last_finite_step": None if last_finite is None else last_finite[0],
        "scalars": {
            "val_loss": _pack(val_rows, 4),
            "train_loss": _pack(_bucket_mean(train_rows), 4),
            "embed_distance": _pack(_bucket_mean(dist_rows), 4),
            "spread_loss": _pack(_bucket_mean(spread_rows), 4),
        },
        "_val_rows": val_rows,
    }


def collect(runs_dir: Path = RUNS) -> dict:
    descriptions, durations = _read_log(runs_dir / "train_all.log")
    pending = []
    if runs_dir.exists():
        for path in runs_dir.iterdir():
            if path.is_dir():
                run = _one(path, descriptions.get(path.name), durations.get(path.name))
                if run is not None:
                    pending.append(run)
    pending.sort(key=lambda run: (ORDER.get(run["name"], 10 if run["name"] != "smoke" else 20), run["name"]))
    peers = {run["name"]: run["_val_rows"] for run in pending}
    spare = 0
    runs = []
    for run in pending:
        color = COLORS.get(run["name"])
        if color is None:
            color = FALLBACK_COLORS[spare % len(FALLBACK_COLORS)]
            spare += 1
        run["color"] = color
        run["summary"] = _summary(
            run["name"],
            run["_val_rows"],
            run["nan_step"],
            run["best_val"],
            run["best_step"],
            run["final_val"],
            None if run["last_finite_step"] is None else (run["last_finite_step"], run["last_finite_val"]),
            peers,
            run["uniform_loss"],
        )
        run["samples"] = _samples(
            runs_dir / run["name"] / "samples",
            [(run["best_step"], "best validation"), (run["final_step"], "last check")],
        )
        del run["_val_rows"]
        runs.append(run)
    return {"uniform_loss": round(UNIFORM, 4), "runs": runs}


def _payload() -> bytes:
    return json.dumps(collect(), allow_nan=False).encode()


class Handler(CloudHandler):
    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/runs.json":
            self._send(200, _payload(), "application/json")
            return
        if path in ("/", "/dashboard.html"):
            self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            return
        if path == "/api/greedy":
            query = parse_qs(urlparse(self.path).query)
            try:
                payload = greedy_sample(query.get("run", [""])[0], query.get("which", ["best"])[0])
            except Exception as exc:
                self._json(400, {"error": str(exc)})
                return
            self._json(200, payload)
            return
        super().do_GET()

    def log_message(self, fmt, *args):
        print(f"{self.address_string()} {fmt % args}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Serve the R3 runs and the width-3 embeddings on one port")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"http://{args.host}:{args.port}", flush=True)
    print(f"http://{args.host}:{args.port}/embeddings", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
