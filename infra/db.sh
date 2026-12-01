#!/usr/bin/env bash
# Start/stop one benchmark database with the shared limits from docker-compose.yml.
#   bash infra/db.sh up <db>       start fresh (wipes infra/volumes/<db>; other DBs are stopped)
#   bash infra/db.sh down [<db>]   stop one, or all
#   bash infra/db.sh info <db>     show image + cpu/mem limits of the running container
# <db>: brinicle | qdrant | chroma | weaviate | milvus.   Env: CPUS (default 2), MEM (default 2g),
#      PULL=1 to pull the image first (e.g. a new ghcr.io/bicardinal/brinicle:latest)
set -euo pipefail
export HOST_UID="${HOST_UID:-$(id -u)}" HOST_GID="${HOST_GID:-$(id -g)}"
cd "$(dirname "$0")"
DBS="brinicle qdrant chroma weaviate milvus"
DC="docker compose -f docker-compose.yml"
cmd="${1:-}"; db="${2:-}"

all_profiles() { for d in $DBS; do printf -- "--profile %s " "$d"; done; }

case "$cmd" in
  up)
    [[ " $DBS " == *" $db "* ]] || { echo "unknown db '$db' (one of: $DBS)"; exit 1; }
    # keep the previous container's logs (e.g. to diagnose a crash) before removing it
    mkdir -p ../results/server_logs
    for c in $($DC $(all_profiles) ps -aq 2>/dev/null); do
      n=$(docker inspect -f '{{.Name}}' "$c" | tr -d /)
      docker logs --tail 300 "$c" > "../results/server_logs/container_${n}_last.log" 2>&1 || true
    done
    $DC $(all_profiles) down --remove-orphans
    rm -rf "volumes/$db" 2>/dev/null || docker run --rm -v "$PWD/volumes:/v" alpine:latest rm -rf "/v/$db"
    mkdir -p "volumes/$db"
    $DC --profile "$db" up -d ${PULL:+--pull always}
    echo "$db up with CPUS=${CPUS:-2} MEM=${MEM:-2g}"
    ;;
  down)
    if [[ -n "$db" ]]; then $DC --profile "$db" down; else $DC $(all_profiles) down --remove-orphans; fi
    ;;
  info)
    name=$($DC --profile "$db" ps -q | head -1)
    docker inspect "$name" --format 'image={{.Config.Image}} cpus={{.HostConfig.NanoCpus}} mem={{.HostConfig.Memory}} oom={{.State.OOMKilled}}'
    ;;
  *) sed -n 2,7p "$0"; exit 1 ;;
esac
