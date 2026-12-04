import os
import sys
import time
import json
import math
import argparse
import threading
import urllib.request
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import h5py
import psutil
import requests

from common.brinicle_client import BrinicleClient
from common.memory_inspect import CgroupMemoryMonitor

import pymilvus

import chromadb

import weaviate
import weaviate.classes.config as wvc
from weaviate.util import generate_uuid5

from qdrant_client.models import Distance, VectorParams, HnswConfigDiff, SearchParams
from qdrant_client import QdrantClient, models
from common.runtime import (
    load_build_record,
    container_name_for, container_info, start_monitor, exact_ground_truth,
    delete_cutoff, wait_qdrant_indexed,
)
from common.datasets import (
    DATASETS, DEFAULT_DATA_DIR, RESULTS_DIR, K,
    download_if_needed, load_arrays, compute_recalls, prepare_queries,
)




def thread_local_factory(make):

    local = threading.local()

    def get():
        client = getattr(local, "client", None)
        if client is None:
            client = make()
            local.client = client
        return client

    return get


def chunk_queries(queries, B):
    n = queries.shape[0]
    return [(s, queries[s:s + B]) for s in range(0, n, B)]


def normalize_row(ids, K):
    row = [int(x) for x in ids[:K]]
    if len(row) < K:
        row = row + [-1] * (K - len(row))
    return row


def _warmup(ex, search_batch_fn, sample_chunk, C):

    barrier = threading.Barrier(C)

    def w():
        try:
            barrier.wait(timeout=60)
        except Exception:
            pass
        try:
            search_batch_fn(sample_chunk)
        except Exception:
            pass

    futures = [ex.submit(w) for _ in range(C)]
    for f in futures:
        try:
            f.result(timeout=180)
        except Exception:
            pass


def run_search_harness(search_batch_fn, queries, gt_subset, args, build_latency, N, dim):

    B = max(1, args.batch_size)
    C = max(1, args.concurrency)
    nq_total = queries.shape[0]
    chunks = chunk_queries(queries, B)
    preds = np.full((nq_total, K), -1, dtype=np.int64)

    def worker(start, chunk):
        q0 = time.perf_counter()
        rows = search_batch_fn(chunk)
        q1 = time.perf_counter()
        ids_2d = np.asarray([normalize_row(r, K) for r in rows], dtype=np.int64)
        return start, ids_2d, (q1 - q0)

    per_batch_latencies = []
    collected = []
    with ThreadPoolExecutor(max_workers=C) as ex:
        _warmup(ex, search_batch_fn, chunks[0][1], C)

        t0 = time.perf_counter()
        futures = [ex.submit(worker, s, c) for (s, c) in chunks]
        for fut in as_completed(futures):
            start, ids_2d, lat = fut.result()
            per_batch_latencies.append(lat)
            collected.append((start, ids_2d))
        t1 = time.perf_counter()

    for start, ids_2d in collected:
        preds[start:start + ids_2d.shape[0], :] = ids_2d

    search_wall = t1 - t0
    lat = np.asarray(per_batch_latencies, dtype=np.float64)
    qps = nq_total / search_wall if search_wall > 0 else float("inf")

    recalls = compute_recalls(preds, gt_subset, K)

    results = {
        "vectors": N,
        "dim": dim,
        "queries": int(nq_total),
        "params": {"M": args.m, "ef_construction": args.efc, "ef_search": args.efs, "seed": args.seed},
        "build_latency": build_latency,
        "search_avg_latency": float(np.mean(lat)),
        "search_p50_latency": float(np.percentile(lat, 50)),
        "search_p95_latency": float(np.percentile(lat, 95)),
        "search_p99_latency": float(np.percentile(lat, 99)),
        "qps": qps,
        "search_wall_time": search_wall,
        "batch_size": B,
        "concurrency": C,
        "latency_granularity": "per_query" if B == 1 else "per_request_batch",
    }
    results.update(recalls)

    return results



def run_benchmark_qdrant_build(X, args):
    """
    $ docker run -p 6333:6333 -p 6334:6334 qdrant/qdrant
    """
    args.efs = max(K, args.efs)
    storage = "on-disk" if args.qdrant_on_disk else "in-memory"
    print(f"[build] Creating QdrantANN(M={args.m}, efc={args.efc}, efs={args.efs}) [gRPC, float32, {storage}]")
    client = QdrantClient(host="localhost", grpc_port=6334, prefer_grpc=True, timeout=600)
    if client.collection_exists(collection_name="bench"):
        client.delete_collection(collection_name="bench")

    client.create_collection(
        collection_name="bench",
        vectors_config=VectorParams(
            size=X.shape[1], distance=Distance.EUCLID, on_disk=args.qdrant_on_disk
        ),
        hnsw_config=HnswConfigDiff(m=args.m, ef_construct=args.efc, on_disk=args.qdrant_on_disk),
        optimizers_config=models.OptimizersConfigDiff(
            default_segment_number=max(1, args.qdrant_segments),
        ),
    )
    ids = list(range(X.shape[0]))
    t0 = time.perf_counter()
    client.upload_collection(
        collection_name="bench",
        vectors=X,
        ids=ids,
        parallel=8,
        batch_size=256,
        wait=False,
    )
    info = wait_qdrant_indexed(client, "bench", expected_points=X.shape[0])
    build_latency = time.perf_counter() - t0
    args.engine_info = {
        "segments_count": getattr(info, "segments_count", None),
        "indexed_vectors_count": getattr(info, "indexed_vectors_count", None),
        "points_count": getattr(info, "points_count", None),
        "on_disk": args.qdrant_on_disk,
        "transport": "grpc",
    }
    print(f"[build] Done in {build_latency:.3f}s (green/indexed). {args.engine_info}")
    if args.delete:
        to_remove = ids[delete_cutoff(len(ids)):]
        client.delete(
            collection_name="bench",
            points_selector=to_remove,
        )
        print(f"[delete] Deleted 10% of data from the index")

    return build_latency


def make_qdrant_search_fn(args, N, dim):
    efs = max(K, args.efs)
    GRPC_CHUNK = 1024

    def make():
        return QdrantClient(host="localhost", grpc_port=6334, prefer_grpc=True)

    get_client = thread_local_factory(make)
    setup = make()
    params = models.SearchParams(hnsw_ef=efs, exact=False)

    def search_batch_fn(chunk):
        client = get_client()
        reqs = [
            models.QueryRequest(
                query=v.tolist(),
                limit=K,
                params=params,
                with_payload=False,
                with_vector=False,
            )
            for v in chunk
        ]
        out = []
        for i in range(0, len(reqs), GRPC_CHUNK):
            resp = client.query_batch_points(collection_name="bench", requests=reqs[i:i + GRPC_CHUNK])
            for r in resp:
                out.append([int(p.id) for p in r.points])
        return out

    def teardown():
        try:
            setup.close()
        except Exception:
            pass

    return search_batch_fn, teardown


def run_benchmark_brinicle_build(X, args):
    """brinicle-server in Docker: `bash infra/db.sh up brinicle` (BUILD=1 to rebuild the image)."""
    args.efs = max(K, args.efs)
    print(f"[build] Creating Brinicle(M={args.m}, efc={args.efc}, efs={args.efs})")
    idx_name = "brinicle_bench"
    client = BrinicleClient()
    client.create_index(
        index_name=idx_name,
        M=args.m,
        dim=X.shape[1],
        ef_construction=args.efc,
        ef_search=args.efs,
        seed=args.seed,
    )
    ids = [str(x) for x in range(X.shape[0])]
    t0 = time.perf_counter()
    client.build(idx_name, ids, X)
    build_latency = time.perf_counter() - t0
    print(f"[build] Done in {build_latency:.3f}s.")
    if args.delete:
        to_remove = ids[delete_cutoff(len(ids)):]
        client.delete_items(
            index_name=idx_name,
            external_ids=to_remove,
        )
        print(f"[delete] Deleted 10% of data from the index")
    return build_latency


def make_brinicle_search_fn(args, N, dim):
    efs = max(K, args.efs)
    idx_name = "brinicle_bench"
    n_jobs = max(1, args.brinicle_njobs)

    setup = BrinicleClient()
    get_client = thread_local_factory(BrinicleClient)

    def search_batch_fn(chunk):
        rows = get_client().search_batch(idx_name, chunk, k=K, efs=efs, n_jobs=n_jobs)
        return [[int(x) for x in row] for row in rows]

    def teardown():
        try:
            setup.close()
        except Exception:
            pass

    return search_batch_fn, teardown


def create_chroma_collection(client, args):
    """Chroma >= 1.0 takes HNSW settings via `configuration`; older servers via `hnsw:*` metadata."""
    hnsw = {"space": "l2", "max_neighbors": args.m, "ef_construction": args.efc, "ef_search": args.efs}
    try:
        col = client.create_collection(name="bench", configuration={"hnsw": hnsw})
    except TypeError:
        col = client.create_collection(
            name="bench",
            metadata={
                "hnsw:space": "l2",
                "hnsw:M": args.m,
                "hnsw:construction_ef": args.efc,
                "hnsw:search_ef": args.efs,
            },
        )
    cfg = getattr(col, "configuration", None) or getattr(col, "metadata", None)
    print(f"[build] chroma collection config: {cfg}")
    args.engine_info = {"collection_config": str(cfg)}
    return col


def run_benchmark_chroma_build(X, args):
    """
    $ docker run -v ./chroma-data:/data -p 8000:8000 chromadb/chroma
    """
    args.efs = max(K, args.efs)
    print(f"[build] Creating ChromaDB(M={args.m}, efc={args.efc}, efs={args.efs})")
    client = chromadb.HttpClient(host="localhost", port=8000)
    try:
        client.delete_collection(name="bench")
    except:
        pass
    collection = create_chroma_collection(client, args)
    ids = [str(i) for i in range(X.shape[0])]
    batch_size = 4096
    t0 = time.perf_counter()

    for i in range(0, len(ids), batch_size):
        batch_ids = ids[i:i + batch_size]
        batch_embeddings = X[i:i + batch_size].tolist()
        collection.add(
            ids=batch_ids,
            embeddings=batch_embeddings
        )

    build_latency = time.perf_counter() - t0
    print(f"[build] Done in {build_latency:.3f}s.")
    if args.delete:
        to_remove = ids[delete_cutoff(len(ids)):]
        collection.delete(ids=to_remove)
        print(f"[delete] Deleted 10% of data from the index")
    return build_latency


def make_chroma_search_fn(args, N, dim):
    def make():
        client = chromadb.HttpClient(host="localhost", port=8000)
        return client.get_collection("bench")

    get_collection = thread_local_factory(make)

    def search_batch_fn(chunk):
        collection = get_collection()
        res = collection.query(query_embeddings=chunk.tolist(), n_results=K, include=["distances"])
        # res['ids'] is a list-of-lists, one row per query; ids are strings.
        return [[int(x) for x in row] for row in res["ids"]]

    def teardown():
        pass

    return search_batch_fn, teardown


def run_benchmark_weaviate_build(X, args):
    """
    docker compose up -d
    """
    args.efs = max(K, args.efs)
    print(f"[build] Creating Weaviate(M={args.m}, efc={args.efc}, efs={args.efs})")
    client = weaviate.connect_to_local()
    n = X.shape[0]
    try:
        if client.collections.exists("Bench"):
            client.collections.delete("Bench")

        collection = client.collections.create(
            name="Bench",
            vector_index_config=wvc.Configure.VectorIndex.hnsw(
                distance_metric=wvc.VectorDistances.L2_SQUARED,
                max_connections=args.m,
                ef_construction=args.efc,
                ef=args.efs,
            ),
            properties=[
                wvc.Property(name="original_id", data_type=wvc.DataType.INT)
            ]
        )

        t0 = time.perf_counter()

        with collection.batch.fixed_size(batch_size=4096) as batch:
            for i in range(n):
                batch.add_object(
                    properties={"original_id": i},
                    vector=X[i].tolist(),
                    uuid=generate_uuid5(i)
                )

        build_latency = time.perf_counter() - t0
        failed = len(collection.batch.failed_objects or [])
        args.engine_info = {"failed_objects": failed}
        if failed:
            raise RuntimeError(f"weaviate rejected {failed} of {X.shape[0]} objects; results would be invalid")
        print(f"[build] Done in {build_latency:.3f}s.")
        if args.delete:
            delete_start = delete_cutoff(n)
            for i in range(delete_start, n):
                collection.data.delete_by_id(uuid=generate_uuid5(i))
            print(f"[delete] Deleted 10% of data from the index")
        return build_latency
    finally:
        client.close()


def make_weaviate_search_fn(args, N, dim):
    # Weaviate has no multi-query request. To match the server-side parallelism the
    # other engines get from native batch calls, each request batch is fanned out over
    # --weaviate-inner-concurrency in-flight queries (thread-local gRPC clients).
    inner = max(1, args.weaviate_inner_concurrency)
    clients = []
    lock = threading.Lock()

    def make():
        c = weaviate.connect_to_local()
        with lock:
            clients.append(c)
        return c.collections.get("Bench")

    get_collection = thread_local_factory(make)
    pool = ThreadPoolExecutor(max_workers=inner) if inner > 1 else None

    def one(v):
        response = get_collection().query.near_vector(
            near_vector=v.tolist(),
            limit=K,
            return_properties=["original_id"],
        )
        return [int(o.properties["original_id"]) for o in response.objects]

    def search_batch_fn(chunk):
        if pool is None or len(chunk) == 1:
            return [one(v) for v in chunk]
        return list(pool.map(one, chunk))

    def teardown():
        if pool:
            pool.shutdown(wait=True)
        for c in clients:
            try:
                c.close()
            except Exception:
                pass

    return search_batch_fn, teardown


def run_benchmark_milvus_build(X, args):
    """
        $ curl -sfL https://raw.githubusercontent.com/milvus-io/milvus/master/scripts/standalone_embed.sh -o standalone_embed.sh
        $ bash standalone_embed.sh start
    """
    collection_name = "bench_milvus"
    dim = X.shape[1]
    pymilvus.connections.connect("default", host="localhost", port="19530")
    client = pymilvus.MilvusClient(
        uri="http://localhost:19530",
    )
    if pymilvus.utility.has_collection(collection_name):
        pymilvus.utility.drop_collection(collection_name)
    fields = [
        pymilvus.FieldSchema(name="id", dtype=pymilvus.DataType.INT64, is_primary=True, auto_id=False),
        pymilvus.FieldSchema(name="embedding", dtype=pymilvus.DataType.FLOAT_VECTOR, dim=dim, mmap_enabled=True)
    ]
    schema = pymilvus.CollectionSchema(fields, description="Benchmark collection")
    client.create_collection(collection_name=collection_name, schema=schema, properties={"mmap.enabled": "true"})
    collection = pymilvus.Collection(collection_name)
    print(f"[build] Inserting {X.shape[0]} vectors...")
    t0 = time.perf_counter()
    batch_size = 5000
    for i in range(0, X.shape[0], batch_size):
        end = min(i + batch_size, X.shape[0])
        ids = list(range(i, end))
        embeddings = X[i:end].tolist()
        collection.insert([ids, embeddings])
    # Seal all segments so the index covers every row.
    collection.flush()
    print(f"[build] Creating HNSW index (M={args.m}, efc={args.efc})...")
    index_params = {
        "metric_type": "L2",
        "index_type": "HNSW",
        "params": {"M": args.m, "efConstruction": args.efc, "mmap.enabled": "true"}
    }
    collection.create_index(field_name="embedding", index_params=index_params)
    pymilvus.utility.wait_for_index_building_complete(collection_name)
    collection.load()
    build_latency = time.perf_counter() - t0
    try:
        segs = pymilvus.utility.get_query_segment_info(collection_name)
        args.engine_info = {"segments_count": len(segs), "segment_rows": [s.num_rows for s in segs]}
    except Exception as e:
        args.engine_info = {"segments_error": str(e)}
    print(f"[build] Done in {build_latency:.3f}s. {args.engine_info}")

    if args.delete:
        delete_start = delete_cutoff(X.shape[0])
        ids_to_remove = list(range(delete_start, X.shape[0]))
        expr = f"id in {ids_to_remove}"
        collection.delete(expr)
        print(f"[delete] Deleted 10% of data from the index")

    return build_latency


def make_milvus_search_fn(args, N, dim):
    efs = max(K, args.efs)
    pymilvus.connections.connect("default", host="localhost", port="19530")
    collection = pymilvus.Collection("bench_milvus")
    collection.load()
    search_params = {"metric_type": "L2", "params": {"ef": efs}}
    extra = {"consistency_level": "Strong"} if args.delete else {}

    def search_batch_fn(chunk):
        # data=[q1..qn] is the native nq batch; res[i] are hits for query i.
        res = collection.search(
            data=chunk.tolist(),
            anns_field="embedding",
            param=search_params,
            limit=K,
            **extra,
        )
        return [[int(h.id) for h in res[i]] for i in range(len(res))]

    def teardown():
        try:
            collection.release()
        except Exception:
            pass

    return search_batch_fn, teardown


ENGINES = {
    "qdrant":   (run_benchmark_qdrant_build,   make_qdrant_search_fn),
    "brinicle": (run_benchmark_brinicle_build, make_brinicle_search_fn),
    "chroma":   (run_benchmark_chroma_build,   make_chroma_search_fn),
    "weaviate": (run_benchmark_weaviate_build, make_weaviate_search_fn),
    "milvus":   (run_benchmark_milvus_build,   make_milvus_search_fn),
}




AVG_KEYS = [
    "search_avg_latency", "search_p50_latency", "search_p95_latency",
    "search_p99_latency", "qps", "search_wall_time", "recall@10",
]


def main():
    process = psutil.Process(os.getpid())
    p = argparse.ArgumentParser(description="Batch/concurrent benchmark of vector databases on ANN datasets")
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--dataset", type=str, default="sift-128",
                   choices=list(DATASETS.keys()),
                   help="Dataset to use for benchmarking")
    p.add_argument("--db", type=str, default="brinicle", choices=list(ENGINES.keys()))
    p.add_argument("--m", type=int, default=16)
    p.add_argument("--efc", type=int, default=200, help="ef_construction")
    p.add_argument("--efs", type=int, default=64, help="ef_search")
    p.add_argument("--max-queries", type=int, default=10000)
    p.add_argument("--sample", action="store_true", help="randomly sample queries instead of first N")
    p.add_argument("--delete", action="store_true", help="Intentionally remove 10 percent of the data tail after build")
    p.add_argument("--seed", type=int, default=123)
    # Batch-mode dials
    p.add_argument("--batch-size", type=int, default=1,
                   help="Queries per request. 1 = one query/request; >1 = native multi-query batch where supported")
    p.add_argument("--concurrency", type=int, default=1,
                   help="Parallel client workers (ThreadPoolExecutor) dispatching requests")
    p.add_argument("--tag", type=str, default="", help="Suffix for the result file name (e.g. a brinicle version)")
    p.add_argument("--qdrant-segments", type=int, default=1, help="Target number of Qdrant segments")
    p.add_argument("--qdrant-on-disk", action="store_true",
                   help="Store Qdrant vectors + HNSW on disk (memmap) for a disk-vs-disk comparison with brinicle")
    p.add_argument("--brinicle-njobs", type=int, default=2,
                   help="brinicle server-side batch parallelism (n_jobs). Match the container's CPU limit.")
    p.add_argument("--weaviate-inner-concurrency", type=int, default=2,
                   help="In-flight single queries per Weaviate request batch (it has no multi-query API). "
                        "Match the container's CPU limit.")
    p.add_argument("--trials", type=int, default=10, help="Search repetitions to average")
    p.add_argument("--reuse-index", action="store_true",
                   help="Skip the build and search the index server_single built in the running container")
    args = p.parse_args()

    dataset_config = DATASETS[args.dataset]
    data_dir = args.data_dir
    data_dir.mkdir(parents=True, exist_ok=True)
    h5_path = data_dir / dataset_config["filename"]
    download_if_needed(dataset_config["url"], h5_path)

    with h5py.File(h5_path, "r") as src:
        print("[hdf5] keys:", list(src.keys()))
        for k in ["train", "test", "neighbors"]:
            ds = src[k]
            print(f"[hdf5] {k}: shape={ds.shape}, dtype={ds.dtype}")

    print("[load] Loading arrays into memory...")
    X, Q, GT = load_arrays(h5_path)
    print(f"[load] X: {X.shape} float32, Q: {Q.shape} float32, GT: {GT.shape} int32")
    print("[db] ", args.db)
    print(f"[mode] batch_size={args.batch_size} concurrency={args.concurrency} trials={args.trials}")

    if args.delete:
        print(f"[delete] Checking the delete scenario")

    build_fn, make_search_fn = ENGINES[args.db]
    args.engine_info = {}
    container_name = container_name_for(args.db)
    env_info = container_info(container_name)
    print(f"[env] {env_info}")

    if args.reuse_index:
        # Search the index server_single built in this same container (no rebuild).
        rec = load_build_record(args, env_info)
        build_latency = rec["build_latency"]
        build_peak_mb = rec["build_mem_peak_mb"]
        build_mem_report = rec["build_mem_report_mb"]
        args.engine_info = rec.get("engine_info") or {}
        if args.delete:
            raise RuntimeError("--reuse-index with --delete is not supported")
    else:
        mon = start_monitor(container_name)
        build_latency = build_fn(X, args)
        build_peak_mb = None
        build_mem_report = None
        if mon:
            mon.stop()
            build_peak_mb = mon.peak_bytes / (1024 * 1024)
            build_mem_report = mon.peak_report_mb()

    N, dim = X.shape[0], X.shape[1]
    if args.delete:
        cut = delete_cutoff(N)
        print(f"[delete] Recomputing exact ground truth over the {cut} remaining vectors...")
        GT = exact_ground_truth(X[:cut], Q, K)
    del X

    queries, idxs = prepare_queries(Q, args)
    gt_subset = GT[idxs]

    search_batch_fn, teardown = make_search_fn(args, N, dim)
    batch_results = None
    search_peak_sum = 0.0
    search_peak_count = 0
    search_report_sum = None
    try:
        for trial in range(args.trials):
            mon = start_monitor(container_name)
            results = run_search_harness(search_batch_fn, queries, gt_subset, args, build_latency, N, dim)
            if mon:
                mon.stop()
                search_peak_sum += mon.peak_bytes / (1024 * 1024)
                search_peak_count += 1
                rep = mon.peak_report_mb()
                if search_report_sum is None:
                    search_report_sum = dict(rep)
                else:
                    for rk in search_report_sum:
                        search_report_sum[rk] += rep[rk]

            if batch_results:
                for key in AVG_KEYS:
                    batch_results[key] += results[key]
            else:
                batch_results = results
            print(f"[trial {trial + 1}/{args.trials}] qps={results['qps']:.1f} "
                  f"recall@10={results['recall@10']:.5f} wall={results['search_wall_time']:.3f}s")
    finally:
        teardown()

    # Average the accumulated metrics.
    batch_results["build_mem_peak_mb"] = build_peak_mb
    batch_results["build_mem_report_mb"] = build_mem_report
    batch_results["search_mem_peak_mb_avg"] = (search_peak_sum / search_peak_count) if search_peak_count else None
    batch_results["search_mem_report_mb_avg"] = (
        {rk: v / search_peak_count for rk, v in search_report_sum.items()} if search_report_sum else None
    )
    for key in AVG_KEYS:
        batch_results[key] /= args.trials

    output_dir = RESULTS_DIR / ("server_batch" if not args.delete else "server_batch_delete")
    output_dir.mkdir(parents=True, exist_ok=True)

    base_filename = (
        f"dbs_{args.db}_{args.dataset}_{args.m}m_{args.efc}efc_{args.efs}efs"
        f"_b{args.batch_size}_c{args.concurrency}"
    )
    if args.tag:
        base_filename += f"_{args.tag}"
    json_path = output_dir / f"{base_filename}.json"

    output_data = {
        "database": args.db,
        "dataset": args.dataset,
        "m": args.m,
        "ef_search": args.efs,
        "ef_construction": args.efc,
        "batch_size": args.batch_size,
        "concurrency": args.concurrency,
        "qdrant_on_disk": args.qdrant_on_disk,
        "build_latency": build_latency,
        "index_reused": bool(args.reuse_index),
        "build_mem_peak_mb": build_peak_mb,
        "build_mem_report_mb": build_mem_report,
        "brinicle_njobs": args.brinicle_njobs if args.db == "brinicle" else None,
        "weaviate_inner_concurrency": args.weaviate_inner_concurrency if args.db == "weaviate" else None,
        "environment": env_info,
        "engine_info": args.engine_info,
        "ground_truth": "recomputed_after_delete" if args.delete else "dataset",
        "results": batch_results
    }

    with open(json_path, 'w') as f:
        json.dump(output_data, f, indent=4)
    print(f"\n[save] Results saved to {json_path}")

    print(json.dumps(output_data, indent=4))


if __name__ == "__main__":
    main()
