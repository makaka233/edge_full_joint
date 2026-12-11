#!/usr/bin/env bash
# Same frozen physics / source learning, two independent seeds. Two processes
# concurrently (one standalone 168GS, one uninterrupted 336GS prefix) per seed.
# Run on dedicated hardware. No model/checkpoint upload. No artificial failures.
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
BASE="results/formal168_seed13_14"
LONG="results/formal336_seed13_14"
if [ -e "$BASE" ] || [ -e "$LONG" ]; then
  echo 'Refusing to overwrite an existing official acceptance result.' >&2
  exit 2
fi
mkdir -p acceptance
python scripts/preflight_official.py --enforce --min-memory-gib "${REQUIRED_RAM_GIB:-8}" \
  --min-disk-gib "${REQUIRED_DISK_GIB:-8}" --output acceptance/preflight_official.json
bash run.sh prepare > acceptance/build_official.log 2>&1
bash run.sh check > acceptance/strict_unit_tests_official.log 2>&1
mkdir -p "$BASE" "$LONG"
for seed in 13 14; do
  echo "Launching paired frozen official 168GS + continuous-336GS first168: Seed$seed"
  (bash run.sh train --seeds "$seed" --steps 168 --traffic-scale 1.0 \
    --checkpoint-every 8 --output "$BASE" > "acceptance/formal168_seed${seed}.log" 2>&1) &
  a=$!
  (bash run.sh train --seeds "$seed" --steps 336 --stop-after 168 \
    --traffic-scale 1.0 --checkpoint-every 8 --output "$LONG" \
    > "acceptance/formal336_prefix_seed${seed}.log" 2>&1) &
  b=$!
  set +e
  wait "$a";status_a=$?
  wait "$b";status_b=$?
  set -e
  echo "Seed$seed phase-1 exits standalone=$status_a continuous_prefix=$status_b"
  test "$status_a" -eq 0 && test "$status_b" -eq 0 || exit 4
  source_cp="$LONG/seed${seed}_checkpoints/gs00168"
  test -f "$source_cp/physical.bin" || { echo "Missing Seed$seed 168 checkpoint" >&2;exit 5; }
  sha256sum "$source_cp/physical.bin" | awk '{print $1}' > "$LONG/seed${seed}_physical168_sha256.txt"
  cp "$source_cp/manifest.json" "$LONG/seed${seed}_manifest168.json"
  bash run.sh resume --seeds "$seed" --steps 336 --traffic-scale 1.0 \
    --checkpoint-every 8 --resume "$source_cp" --output "$LONG" \
    > "acceptance/formal336_resume_seed${seed}.log" 2>&1
  echo "Seed$seed 168/336 actual physical sequence completed"
done
python scripts/verify_official.py "$BASE" "$LONG" > acceptance/official_G5_verification.json
cat acceptance/official_G5_verification.json
python scripts/validate_official_metrics.py "$BASE" --seeds 13 14 --steps 168 \
  --output acceptance/formal168_metrics.json
python scripts/validate_official_metrics.py "$LONG" --seeds 13 14 --steps 336 \
  --output acceptance/formal336_metrics.json
# Fail closed until original Python-P9 / C++ physical trace comparisons exist.
python scripts/release_gate.py --unit-log acceptance/strict_unit_tests_official.log --strict
# An engineering release does not assert D/T convergence or optimized physics.
echo 'Strict engineering acceptance passed; convergence remains unproven.' 
