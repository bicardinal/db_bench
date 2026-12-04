#!/usr/bin/env bash
# Server benchmarks under the shared container limits (CPUS/MEM, default 2 / 2g).
#   SERVERS="brinicle qdrant chroma weaviate milvus" bash tools/run_server_suite.sh [datasets...]
#   (default datasets: mnist-784 fashion-mnist-784 sift-128)
# Env: PY (default .venv/bin/python), SERVERS (default "brinicle"), FORCE=1 to rerun,
#      TAG (suffix for result files, e.g. a brinicle version: BRINICLE_IMAGE=brinicle:0.1.5 TAG=v0.1.5),
#      BENCH_RESULTS_DIR (default results) for scratch runs, EXTRA (extra args for every run,
#      e.g. "--max-queries 200 --trials 1" for a smoke test),
#      REUSE=0 to rebuild the index for every workload (default: build once per server+dataset).
# The index is built once per server and dataset (by the single run, on a fresh server);
# conc8 and batch100 then search that same index (server_batch --reuse-index). If the single
# result already exists and is skipped, the next workload builds on a fresh server instead.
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

container_name() {
  case "$1" in
    brinicle) echo brinicle_container ;; qdrant) echo qdrant_bench ;; chroma) echo chroma_bench ;;
    weaviate) echo weaviate_bench ;; milvus) echo milvus-standalone ;;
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

BUILT=""  # "<db>/<dataset>" whose index server_single built in the running container

run() {  # name, result-json, module, args...
  local name="$1" out="$RES/$2" mod="$3"; shift 3
  if [[ -z "${FORCE:-}" && -f "$out" ]]; then echo "[$(date +%T)] $name: exists, skipping"; return; fi
  local reuse=""
  if [[ "${REUSE:-1}" == 1 && "$mod" == benchmarks.server_batch && "$BUILT" == "$db/$ds" ]] \
     && curl -sf "$(health_url "$db")" >/dev/null; then
    reuse="--reuse-index"
  fi
  echo "[$(date +%T)] $name${reuse:+ (reusing index)}"
  if [[ -z "$reuse" ]]; then
    BUILT=""
    fresh_server "$db" || { echo "   $db did not become ready ($(health_url "$db")) (see $LOG_DIR/${db}_up.log)"; return; }
  fi
  set -- "$@" $reuse
  # Run the benchmark, but stop it as soon as the database container dies (e.g. OOM),
  # instead of letting the client retry against a dead server.
  PYTHONUNBUFFERED=1 "$PY" -W ignore -m "$mod" "$@" ${EXTRA:-} > "$LOG_DIR/$name.log" 2>&1 &
  local pid=$! cname; cname="$(container_name "$db")"
  while kill -0 "$pid" 2>/dev/null; do
    if [[ "$(docker inspect -f '{{.State.Running}}' "$cname" 2>/dev/null)" != "true" ]]; then
      local oom; oom="$(docker inspect -f '{{.State.OOMKilled}}' "$cname" 2>/dev/null)"
      kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
      docker logs --tail 300 "$cname" > "$LOG_DIR/${name}_container.log" 2>&1
      echo "   SERVER DIED (OOMKilled=$oom; see $LOG_DIR/${name}_container.log)"
      BUILT=""
      return
    fi
    sleep 5
  done
  if wait "$pid"; then
    [[ "$mod" == benchmarks.server_single ]] && BUILT="$db/$ds"
    "$PY" - "$out" <<'PYEOF'
import json, sys
r = json.load(open(sys.argv[1])); flat = dict(r)
for v in r.values():
    if isinstance(v, dict): flat.update(v)
keys = ("build_latency", "qps", "recall@10", "search_p50_latency", "search_p99_latency")
print("   ", {k: round(flat[k], 5) for k in keys if isinstance(flat.get(k), float)})
PYEOF
  else
    BUILT=""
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
