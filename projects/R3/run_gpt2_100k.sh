#!/usr/bin/env bash
# Two 100k runs, in order, for the Kubuntu machine with the RTX 2060 Super.
#
# Same world stack as r3_world_1024_nonorm_32bit: width 3, shared maps, no
# residual LayerNorm, weight decay 0, IEEE float32, learning rate 6e-4,
# gradient clip 1.0, 100,000 steps, validation every 2,000. The vocabulary is
# the GPT-2 list, 50,257, which is the baseline's vocabulary. Logged
# cross-entropy therefore sits on the same axis as baseline_100k. Uniform loss
# is ln(50257) ≈ 10.83. The byte run's loss is against ln(255) ≈ 5.54.
#
# 1. Cross-entropy only.
#    Writes projects/R3/runs/r3_world_1024_gpt2_32bit_nonorm
# 2. The same training, with the mean Euclidean distance between token rows
#    subtracted. SPREAD is nats per unit of that mean. At initialization the
#    mean is about 0.05, so 1 subtracts about 0.05 nats. The logged train/loss
#    and val/loss stay cross-entropy. The distance is logged separately.
#    Writes projects/R3/runs/r3_world_1024_gpt2_32bit_nonorm_spread
#
# The distance is accumulated in strips. It does not allocate a 50,257² matrix.
# One probe, with the distance term included, picks the batch, and both runs
# use it. The plain run could hold a larger batch; sharing the batch is what
# keeps the token count the same.
#
# Launch from anywhere:
#   ./projects/R3/run_gpt2_100k.sh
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

# Nats subtracted per unit of mean token distance. 0 would make the two runs the same.
SPREAD=1

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
mkdir -p projects/R3/runs
LOG="projects/R3/runs/run_gpt2_100k.log"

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

echo "=== $(date -Is) probing a shared batch with embed spread ${SPREAD} ===" | tee -a "$LOG"
set +e
BATCH="$(
  PYTHONUNBUFFERED=1 uv run python -u projects/R3/train.py \
    --r3-world-1024 \
    --no-residual-norm \
    --float32 \
    --fit-free-gb 1 \
    --weight-decay 0 \
    --embed-spread "$SPREAD" \
    --steps 100000 \
    --val-every 2000 \
    --probe-only \
    2>&1 | tee -a "$LOG" | sed -n 's/^batch: \([0-9][0-9]*\).*/\1/p' | tail -1
)"
probe_status=$?
set -e
if [[ "$probe_status" -ne 0 || -z "${BATCH}" ]]; then
  echo "batch probe did not print a batch" >&2
  exit 1
fi
echo "=== $(date -Is) shared batch ${BATCH} ===" | tee -a "$LOG"

run() {
  echo "=== $(date -Is) $* ===" | tee -a "$LOG"
  PYTHONUNBUFFERED=1 uv run python -u projects/R3/train.py "$@" 2>&1 | tee -a "$LOG"
}

run \
  --r3-world-1024 \
  --no-residual-norm \
  --float32 \
  --weight-decay 0 \
  --steps 100000 \
  --val-every 2000 \
  --batch-size "$BATCH" \
  --run-name r3_world_1024_gpt2_32bit_nonorm

run \
  --r3-world-1024 \
  --no-residual-norm \
  --float32 \
  --weight-decay 0 \
  --steps 100000 \
  --val-every 2000 \
  --batch-size "$BATCH" \
  --embed-spread "$SPREAD" \
  --run-name r3_world_1024_gpt2_32bit_nonorm_spread

echo "=== $(date -Is) both runs finished ===" | tee -a "$LOG"
