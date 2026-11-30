#!/usr/bin/env bash
# Runs page and width-3 embeddings, one process, port 8766.
#
#   ./projects/R3/serve.sh
#
# http://127.0.0.1:8766/            runs
# http://127.0.0.1:8766/embeddings  embeddings
#
# Torch: `uv run` syncs the lock. On Linux that lock installs the CUDA wheel.
# This script refuses to start outside Linux so a Git Bash launch on the 5060
# cannot sync the CPU wheel over the local cu130 install. There, use
# `uv run --no-sync python -u projects/R3/dashboard.py`.

set -euo pipefail

case "$(uname -s)" in
  Linux) ;;
  *)
    echo "This script is for the Kubuntu 2060. Refusing to run on $(uname -s)." >&2
    echo "On Windows, uv run would replace the installed cu130 wheel with the CPU wheel from the lock." >&2
    echo "Use: uv run --no-sync python -u projects/R3/dashboard.py" >&2
    exit 1
    ;;
esac

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
exec uv run python -u projects/R3/dashboard.py --host 127.0.0.1 --port 8766
