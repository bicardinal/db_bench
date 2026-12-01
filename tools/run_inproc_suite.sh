#!/usr/bin/env bash
# Single-core in-process suite: old brinicle vs new brinicle vs FAISS vs hnswlib.
#   bash tools/run_inproc_suite.sh [datasets...]        (default: mnist-784 fashion-mnist-784 sift-128 gist-960)
# Env: CORE (default 2), PY (default .venv/bin/python),
#      OLD_LIB / NEW_LIB (brinicle builds), EXTRA (extra args, e.g. "--efs 128"), FORCE=1 to rerun
# Each run saves its JSON in results/inproc_single/ as soon as it finishes; runs whose
# JSON already exists are skipped, so an interrupted suite resumes where it stopped.
# For stable clocks first run: sudo cpupower -c $CORE frequency-set -g performance
set -uo pipefail
cd "$(dirname "$0")/.."
CORE="${CORE:-2}"
PY="${PY:-.venv/bin/python}"
OLD_LIB="${OLD_LIB:-./_brinicle.cpython-314-x86_64-linux-gnu.so}"
NEW_LIB="${NEW_LIB:-../brinicle/brinicle/_brinicle.cpython-314-x86_64-linux-gnu.so}"
DATASETS=("${@:-mnist-784 fashion-mnist-784 sift-128 gist-960}")
LOG_DIR=results/inproc_single/logs; mkdir -p "$LOG_DIR"

run() {  # name, result-json, args...
  local name="$1" out="results/inproc_single/$2"; shift 2
  if [[ -z "${FORCE:-}" && -f "$out" ]]; then echo "[$(date +%T)] $name: exists, skipping ($out)"; return; fi
  echo "[$(date +%T)] $name"
  PYTHONUNBUFFERED=1 taskset -c "$CORE" "$PY" -m benchmarks.inproc_single "$@" ${EXTRA:-} > "$LOG_DIR/$name.log" 2>&1 \
    && grep -E '"(qps|recall@10|build_latency|search_p99_latency)"' "$LOG_DIR/$name.log" | tr -s ' ' | paste -sd' ' \
    || echo "   FAILED (see $LOG_DIR/$name.log)"
}

for ds in ${DATASETS[@]}; do
  p="16m_200efc_64efs"
  run "brinicle_old_$ds" "engine_brinicle_${ds}_${p}_old.json" --engine brinicle --dataset "$ds" --brinicle-lib "$OLD_LIB" --tag old
  run "brinicle_new_$ds" "engine_brinicle_${ds}_${p}_new.json" --engine brinicle --dataset "$ds" --brinicle-lib "$NEW_LIB" --tag new
  run "faiss_$ds"        "engine_faiss_${ds}_${p}.json" --engine faiss    --dataset "$ds"
  run "hnswlib_$ds"      "engine_hnswlib_${ds}_${p}.json" --engine hnswlib  --dataset "$ds"
done
echo "[$(date +%T)] done"
