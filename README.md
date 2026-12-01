# Vector Database Benchmarking Suite

A benchmarking suite for evaluating vector databases and search engines on standard ANN (Approximate Nearest Neighbor) datasets.

## Installation

```bash
pip install -r requirements.txt
```

## Project Layout

```
benchmarks/
  server_single.py    client-server DBs, one query per request      -> results/server_single/{point,curve,delete}/
  server_batch.py     client-server DBs, batched + concurrent        -> results/server_batch[_delete]/
  inproc_single.py    in-process engines, one query per call (taskset to 1 core) -> results/inproc_single/
  inproc_batch.py     in-process engines, batched, multi-threaded    -> results/inproc_batch/
  experimental/       insert-after-build and scratch experiments (not part of the published results)
common/
  datasets.py         dataset download/loading, query selection, recall@K (shared by every benchmark)
  runtime.py          container limits/image capture, memory monitor, exact ground truth for --delete, Qdrant index wait
  brinicle_client.py  client for the brinicle server (wraps brinicle's own Client)
  memory_inspect.py   cgroup v2 container memory monitor
infra/                docker-compose.yml (all DBs, shared limits) + db.sh (up/down/info); volumes/ is git-ignored
tools/plots.py        recall-latency and memory plots -> plots/
results/legacy_summaries/  hand-collected text summaries from earlier runs
data/                 ann-benchmarks HDF5 files (git-ignored)
```

All commands are run from the repository root (`python -m benchmarks.<name> ...`).
All benchmarks use the same query subset, the same K=10 and the same recall definition (`common/datasets.py`).

## Available Datasets

The benchmark suite supports the following datasets from [ann-benchmarks.com](http://ann-benchmarks.com):

- `sift-128`: SIFT descriptors (128 dimensions, 1M vectors)
- `fashion-mnist-784`: Fashion-MNIST (784 dimensions, 60K vectors)
- `mnist-784`: MNIST digits (784 dimensions, 60K vectors)
- `gist-960`: GIST descriptors (960 dimensions, 1M vectors)

Datasets are automatically downloaded to `data/` if not present.

## Benchmarks

### 1. Database Benchmark (`benchmarks/server_single.py`)

Tests vector databases with client-server architecture.

**Supported databases:**
- Qdrant
- ChromaDB
- Weaviate
- Milvus
- LanceDB
- brinicle

### 2. Embedding Engine Benchmark (`benchmarks/inproc_single.py`)

Tests in-process vector search libraries.

**Supported engines:**
- FAISS
- HNSWLib

### 3. Batched / concurrent benchmarks

```bash
# in-process, 512 queries per call, 2 search threads, 2 build threads
python -m benchmarks.inproc_batch --engine brinicle --dataset sift-128 --batch-size 512 --search-threads 2 --build-threads 2

# client-server, 64 queries per request, 4 concurrent clients
python -m benchmarks.server_batch --db qdrant --dataset sift-128 --batch-size 64 --concurrency 4
```

`inproc_batch` QPS is queries / wall time over the whole search loop; latency percentiles are per call (per batch when batch size > 1).

## Database Setup

Every server runs from `infra/docker-compose.yml` with the **same CPU/memory limits** and pinned images
(brinicle, Qdrant v1.18.2, Chroma 1.5.9, Weaviate 1.40.8, Milvus v2.6.27 standalone with embedded etcd).
Run one database at a time:

```bash
CPUS=2 MEM=2g bash infra/db.sh up qdrant     # wipes infra/volumes/qdrant, stops other DBs
python -m benchmarks.server_single --db qdrant --dataset sift-128
bash infra/db.sh down
```

`<db>` is one of `brinicle | qdrant | chroma | weaviate | milvus`. brinicle runs the official image
`ghcr.io/bicardinal/brinicle:latest` (`PULL=1 bash infra/db.sh up brinicle` fetches the newest; set
`BRINICLE_IMAGE` to test a local build). Containers use host networking, so there is no
Docker NAT in the request path, and it works with VPN firewalls that drop Docker bridge traffic.
Each result JSON records the container image and limits under `environment`.

## Fairness Settings

- **Same graph parameters everywhere:** M, ef_construction and ef_search are passed to every engine
  (Weaviate `maxConnections`/`efConstruction`/`ef`; Chroma `configuration.hnsw`; Milvus `M`/`efConstruction`/`ef`).
- **Build time includes indexing:** Qdrant waits until every point is in an HNSW index (green, indexed = points);
  Milvus does `flush` → `create_index` → wait for index build → `load`; brinicle `finalize()` and Weaviate
  (`ASYNC_INDEXING=false`) index synchronously.
- **One graph per engine:** Qdrant uses `default_segment_number=1` (`--qdrant-segments`), and Milvus flushes before
  indexing. Segment counts are saved in `engine_info`.
- **Lean responses:** Qdrant uses gRPC with no payload; Chroma returns only distances.
- **Batch mode:** Weaviate has no multi-query API, so each batch is spread over `--weaviate-inner-concurrency`
  parallel queries. Set it, and brinicle's `--brinicle-njobs`, to the container's CPU count.
- **Delete scenario (`--delete`):** ground truth is recomputed exactly over the remaining 90%, and Milvus searches
  with `Strong` consistency so deletes are visible.
- **LanceDB:** it has no plain HNSW index. It runs IVF_HNSW_SQ with one partition (a single HNSW graph over
  8-bit codes), embedded rather than as a server. Report it separately.
- **Memory:** `*_mem_peak_mb` is raw cgroup `memory.current`, which includes page cache and is capped at the limit.
  Compare `anon_peak_mb` and `working_set_peak_mb` in `*_mem_report_mb*`.
- **In-process (`inproc_single`, run under `taskset -c N`):** every engine builds with 1 thread and receives numpy
  queries.

## Running Benchmarks

### Basic Usage

**Database Benchmark:**
```bash
python -m benchmarks.server_single --db qdrant --dataset sift-128
```

**Engine Benchmark:**
```bash
cpupower -c 2 frequency-set -g performance
```
```bash
taskset -c 2 python -m benchmarks.inproc_single --engine faiss --dataset mnist-784

```

To benchmark brinicle engine:
```bash
git clone https://github.com/bicardinal/brinicle.git
```
```bash
cd brinicle
```
```bash
bash build.sh
```
Copy brinicle/\_brinicle.cpythons to the ./db_bench directory.
Then:
```bash
cpupower -c 2 frequency-set -g performance
```
```bash
taskset -c 2 python -m benchmarks.inproc_single --engine brinicle --dataset mnist-784
```

### Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--dataset` | Dataset to use: `sift-128`, `fashion-mnist-784`, `mnist-784`, `gist-960` | `sift-128` |
| `--db` / `--engine` | Database or engine to test | `brinicle` / `faiss` |
| `--m` | HNSW M parameter (max connections per layer) | `16` |
| `--efc` | ef_construction (index building quality) | `200` |
| `--efs` | ef_search (search quality/speed tradeoff) | `64` |
| `--max-queries` | Number of queries to run | `10000` |
| `--sample` | Randomly sample queries instead of first N | `False` |
| `--seed` | Random seed for reproducibility | `123` |
| `--data-dir` | Directory for datasets | `./benchmark/data` |

### Example Commands

**Test Qdrant with GIST dataset:**
```bash
python -m benchmarks.server_single --db qdrant --dataset gist-960 --m 32 --efc 400 --efs 100
```

**Test FAISS with Fashion-MNIST:**
```bash
python -m benchmarks.inproc_single --engine faiss --dataset fashion-mnist-784 --m 16 --efc 200
```

**Run with limited queries (faster testing):**
```bash
python -m benchmarks.server_single --db chroma --dataset sift-128 --max-queries 1000
```

## Resource-Constrained Benchmarking

```bash
CPUS=1 MEM=256m bash infra/db.sh up chroma
```

## Output

Benchmarks produce JSON results containing:

```json
{
    "database": "brinicle",
    "dataset": "mnist-784",
    "m": 16,
    "ef_search": 256,
    "ef_construction": 200,
    "build_latency": 146.75613483099733,
    "build_mem_peak_mb": 449.05078125,
    "results": {
        "vectors": 60000,
        "dim": 784,
        "queries": 10000,
        "params": {
            "M": 16,
            "ef_construction": 200,
            "ef_search": 256,
            "seed": 123
        },
        "build_latency": 146.75613483099733,
        "search_avg_latency": 0.0015094422017701435,
        "search_p50_latency": 0.0013791280500299763,
        "search_p95_latency": 0.0025316946043312774,
        "search_p99_latency": 0.0032200705625800774,
        "qps": 663.8943612200715,
        "search_wall_time": 15.300123300500854,
        "recall@10": 0.99982,
        "build_mem_peak_mb": 449.05078125,
        "search_mem_peak_mb_avg": 263.958203125
    }
}
```

**Metrics explained:**
- `build_latency`: Time to build the index (seconds)
- `search_avg_latency`: Average time per query (seconds)
- `search_p50/95/99_latency`: Search stability latency
- `qps`: Queries per second
- `search_wall_time`: Total time for all queries (seconds)
- `recall@10`: Proportion of true neighbors found in top-10 results
- `build_mem_peak_mb`: Build RAM peak
- `search_mem_peak_mb_avg`: Search RAM peak


**How to check OOMKilled?**
```bash
docker inspect <container-name> --format 'Status={{.State.Status}} ExitCode={{.State.ExitCode}} OOMKilled={{.State.OOMKilled}} Error={{.State.Error}} FinishedAt={{.State.FinishedAt}}'
```
If the previous command raised an error, the other option is to do:
```bash
dmesg -T | egrep -i "oom|killed process|out of memory" | tail -n 50
```