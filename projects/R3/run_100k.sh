#!/usr/bin/env bash
# Two 100k runs, in order, for the Kubuntu machine with the RTX 2060 Super.
#
# 1. The original width-240 baseline. Same recipe as the 20k sweep, longer budget.
#    Writes projects/R3/runs/baseline_100k and does not touch runs/baseline.
# 2. The world-1024 byte model with no residual LayerNorm, weight decay 0, and
#    linear shared maps. The radius exponent stays off.
#    Writes projects/R3/runs/r3_world_1024_nonorm_32bit.
#
# Launch from anywhere:
#   ./projects/R3/run_100k.sh
#
# Torch: `uv run` syncs the lock. On Linux that lock installs the PyPI torch
# which depends on cuda-toolkit and the nvidia-*-cu13 packages. That is the
# 2060 wheel. The Windows checkout is different: PyPI torch there is the CPU
# wheel, and the 5060 venv has a local cu130 install that must be kept with
# `uv run --no-sync`. This script refuses to start outside Linux so that
# Windows command is never used here, and so a Git Bash launch on the 5060
# cannot sync the CPU wheel over the live venv.

set -euo pipefail

case "$(uname -s)" in
  Linux) ;;
  *)
    echo "This script is for the Kubuntu 2060. Refusing to run on $(uname -s)." >&2
    echo "On Windows, uv run would replace the installed cu130 wheel with the CPU wheel from the lock." >&2
    exit 1
    ;;
esac

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
mkdir -p projects/R3/runs
LOG="projects/R3/runs/run_100k.log"

echo "=== $(date -Is) checking CUDA torch ===" | tee -a "$LOG"
uv run python - <<'PY' | tee -a "$LOG"
import torch
print(f"torch {torch.__version__}  cuda {torch.version.cuda}")
if not torch.cuda.is_available() or not torch.version.cuda:
    raise SystemExit(
        "CUDA is not available. On the 2060, uv run should sync the lock and pull "
        "the Linux CUDA 13 torch. Do not pass --no-sync, and do not install the Windows cu130 wheel."
    )
name = torch.cuda.get_device_name(0)
print(f"device {name}")
if "2060" not in name:
    raise SystemExit(f"expected the RTX 2060, found {name}")
PY

run() {
  echo "=== $(date -Is) $* ===" | tee -a "$LOG"
  PYTHONUNBUFFERED=1 uv run python -u projects/R3/train.py "$@" 2>&1 | tee -a "$LOG"
}

run \
  --steps 100000 \
  --run-name baseline_100k

run \
  --r3-world-1024-vocab-255 \
  --no-residual-norm \
  --float32 \
  --fit-free-gb 1 \
  --weight-decay 0 \
  --steps 100000 \
  --val-every 2000 \
  --run-name r3_world_1024_nonorm_32bit

echo "=== $(date -Is) both runs finished ===" | tee -a "$LOG"
