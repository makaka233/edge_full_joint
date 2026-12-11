#!/usr/bin/env bash
# Formal training-pipeline integration only: do not adjust physics or algorithms.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/accelerated:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
ACTION="${1:-}"
if [ -z "$ACTION" ]; then
  echo "Usage: ./run.sh {prepare|check|smoke|train|train-safe|resume|evaluate} [options...]" >&2
  exit 2
fi
shift
case "$ACTION" in
  prepare) bash accelerated/build_native.sh "$@" ;;
  check) python -m pytest -q tests/ "$@" ;;
  smoke)
    echo 'ENGINEERING SMOKE: Explicit diagnostic traffic-scale=0.025. NOT official load / NOT convergence evidence.' >&2
    python -u accelerated/run_formal.py --seeds 13 --steps 2 --traffic-scale 0.025 \
      --checkpoint-every 2 --output results/one_click_smoke "$@" ;;
  train) python -u accelerated/run_formal.py "$@" ;;
  train-safe) python -u scripts/restartable_train.py "$@" ;;
  resume) python -u accelerated/run_formal.py "$@" ;;
  evaluate) python -u accelerated/evaluate_formal.py "$@" ;;
  *) echo "Unknown action $ACTION" >&2;exit 2;;
esac
