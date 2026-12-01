#!/usr/bin/env bash
# Server benchmarks under the shared container limits (CPUS/MEM, default 2 / 2g).
#   SERVERS="brinicle qdrant chroma weaviate milvus" bash tools/run_server_suite.sh [datasets...]
#   (default datasets: mnist-784 fashion-mnist-784 sift-128)
# Env: PY (default .venv/bin/python), SERVERS (default "brinicle"), FORCE=1 to rerun,
#      TAG (suffix for result files, e.g. a brinicle version: BRINICLE_IMAGE=brinicle:0.1.5 TAG=v0.1.5),
#      BENCH_RESULTS_DIR (default results) for scratch runs, EXTRA (extra args for every run,
#      e.g. "--max-queries 200 --trials 1" for a smoke test).
# Three workloads per server and dataset:
#   single   sequential single-query requests       (results/server_single/point)
#   conc8    single-query requests, 8 client threads (results/server_batch, b1_c8)
#   batch100 100-query batches, 2 client threads     (results/server_batch, b100_c2)
set -uo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-.venv/bin/python}"
SERVERS=(${SERVERS:-brinicle})
DATASETS=("${@:-mnist-784 fashion-mnist-784 sift-128}")
RES="${BENCH_RESULTS_DIR:-results}"; export BENCH_RESULTS_DIR="$RES"
LOG_DIR="$RES/server_logs"; mkdir -p "$LOG_DIR"
P="16m_200efc_64efs"
T="${TAG:+_$TAG}"

health_url() {
  case "$1" in
    brinicle) echo "http://localhost:1984/health" ;;
    qdrant)   echo "http://localhost:6333/readyz" ;;
    chroma)   echo "http://localhost:8000/api/v2/heartbeat" ;;
    weaviate) echo "http://localhost:8080/v1/.well-known/ready" ;;
    milvus)   echo "http://localhost:9091/healthz" ;;
  esac
}

fresh_server() {  # start $1 with an empty data dir and wait until it answers
  local db="$1" ready="" url; url="$(health_url "$db")"
  bash infra/db.sh up "$db" > "$LOG_DIR/${db}_up.log" 2>&1 || return 1
  for _ in $(seq 180); do
    if curl -sf "$url" >/dev/null; then ready=1; break; fi
    sleep 1
  done
  sleep 2
  [[ -n "$ready" ]]
}

run() {  # name, result-json, module, args...   (every run gets a fresh server)
  local name="$1" out="$RES/$2" mod="$3"; shift 3
  if [[ -z "${FORCE:-}" && -f "$out" ]]; then echo "[$(date +%T)] $name: exists, skipping"; return; fi
  echo "[$(date +%T)] $name"
  fresh_server "$db" || { echo "   $db did not become ready ($(health_url "$db")) (see $LOG_DIR/${db}_up.log)"; return; }
  if PYTHONUNBUFFERED=1 "$PY" -W ignore -m "$mod" "$@" ${EXTRA:-} > "$LOG_DIR/$name.log" 2>&1; then
    "$PY" - "$out" <<'PYEOF'
import json, sys
r = json.load(open(sys.argv[1])); flat = dict(r)
for v in r.values():
    if isinstance(v, dict): flat.update(v)
keys = ("build_latency", "qps", "recall@10", "search_p50_latency", "search_p99_latency")
print("   ", {k: round(flat[k], 5) for k in keys if isinstance(flat.get(k), float)})
PYEOF
  else
    echo "   FAILED (see $LOG_DIR/$name.log)"
  fi
}

for ds in ${DATASETS[@]}; do
  for db in "${SERVERS[@]}"; do
    run "${db}_${ds}_single${T}"   "server_single/point/dbs_${db}_${ds}_${P}${T}.json"   benchmarks.server_single --db "$db" --dataset "$ds" ${TAG:+--tag "$TAG"}
    run "${db}_${ds}_conc8${T}"    "server_batch/dbs_${db}_${ds}_${P}_b1_c8${T}.json"    benchmarks.server_batch  --db "$db" --dataset "$ds" --batch-size 1 --concurrency 8 ${TAG:+--tag "$TAG"}
    run "${db}_${ds}_batch100${T}" "server_batch/dbs_${db}_${ds}_${P}_b100_c2${T}.json"  benchmarks.server_batch  --db "$db" --dataset "$ds" --batch-size 100 --concurrency 2 ${TAG:+--tag "$TAG"}
  done
done
bash infra/db.sh down > /dev/null 2>&1
echo "[$(date +%T)] done"
