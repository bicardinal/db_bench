import os
import sys
import time
import json
import math
import argparse
import urllib.request
from pathlib import Path
import numpy as np
import h5py
import psutil
import requests


try:
	import lancedb
except ModuleNotFoundError:
	lancedb = None  # only needed for --engine/--db lancedb

import hnswlib

import faiss

from common.brinicle_lib import load_vector_engine
VectorEngine = None  # loaded in main() (see --brinicle-lib)
from common.datasets import (
    DATASETS, DEFAULT_DATA_DIR, RESULTS_DIR, K,
    download_if_needed, load_arrays, compute_recalls, prepare_queries,
)


def brinicle_index_path(args, fresh=False):
	"""Per dataset/build index dir. Reusing one path across datasets with different
	dims fails with "dim mismatch" when the stale index is reopened."""
	import shutil
	d = RESULTS_DIR / ".brinicle_index" / f"{args.dataset}_{args.tag or 'default'}"
	if fresh and d.exists():
		shutil.rmtree(d)
	d.mkdir(parents=True, exist_ok=True)
	return str(d / "index")


def run_benchmark_brinicle_build(X, args):
	args.efs = max(K, args.efs)
	print(f"[build] Creating Brinicle(M={args.m}, efc={args.efc}, efs={args.efs})")
	idx_path = brinicle_index_path(args, fresh=True)
	batch_size = 8192
	import shutil
	need = int(2.5 * X.nbytes)  # ingest tmp copy + final index (embeds vectors + graph)
	free = shutil.disk_usage(idx_path.rsplit("/", 1)[0]).free
	if free < need:
		raise RuntimeError(f"[build] not enough disk for brinicle: need ~{need/2**30:.1f} GiB, free {free/2**30:.1f} GiB")
	client = VectorEngine(idx_path, X.shape[1], 0.1, M=args.m, ef_construction=args.efc, ef_search=args.efs, seed=args.seed)
	ids = [str(x) for x in range(X.shape[0])]
	t0 = time.perf_counter()
	client.init(mode="build")
	for b in range(X.shape[0]):
		client.ingest(
			external_id=ids[b],
			vec=X[b],
		)
	client.finalize()
	build_latency = time.perf_counter() - t0
	print(f"[build] Done in {build_latency:.3f}s.")
	return build_latency


def run_benchmark_brinicle_search(Q, GT, args, build_latency, N, dim):
	print(f"[search] K={K}")
	client = VectorEngine(brinicle_index_path(args), Q.shape[1], 0.1)
	# Queries
	nq_total = min(args.max_queries, Q.shape[0])
	rng = np.random.default_rng(args.seed)
	idxs = np.arange(Q.shape[0])
	if args.sample:
		idxs = rng.choice(idxs, size=nq_total, replace=False)
	else:
		idxs = idxs[:nq_total]
	queries = Q[idxs]

	preds = np.empty((nq_total, K), dtype=np.int64)
	# warm up
	labels = client.search(queries[0], k=K, efs=args.efs)
	print(f"[search] Running {nq_total} queries @ top-{K}...")
	t1 = time.perf_counter()
	query_latencies = []
	for i, v in enumerate(queries, start=0):
		q0 = time.perf_counter()
		labels = client.search(v, k=K, efs=args.efs)  # must return list/iterable of IDs
		q1 = time.perf_counter()
		query_latencies.append(q1 - q0)
		labels = [int(x) for x in labels] # back to int so that we can calculate recall
		if len(labels) < K:
			print("returned results is less than K")
			labels = list(labels) + [-1] * (K - len(labels))
		preds[i, :] = np.asarray(labels[:K], dtype=np.int64)
		print(i, end='\r')
	t2 = time.perf_counter()

	search_wall = t2 - t1
	query_latencies = np.array(query_latencies)
	avg_latency = np.mean(query_latencies)
	p50_latency = np.percentile(query_latencies, 50)
	p95_latency = np.percentile(query_latencies, 95)
	p99_latency = np.percentile(query_latencies, 99)
	total_q_time = np.sum(query_latencies)
	qps = nq_total / total_q_time if total_q_time > 0 else float("inf")

	recalls = compute_recalls(preds, GT[idxs], K)

	results = {
		"vectors": N,
		"dim": dim,
		"queries": int(nq_total),
		"params": {"M": args.m, "ef_construction": args.efc, "ef_search": args.efs, "seed": args.seed},
		"build_latency": build_latency,
		"search_avg_latency": avg_latency,
		"search_p50_latency": p50_latency,
		"search_p95_latency": p95_latency,
		"search_p99_latency": p99_latency,
		"qps": qps,                                   # queries per second (measured on per-call time)
		"search_wall_time": search_wall,              # total wall time (s) around search loop
	}
	results.update(recalls)

	return results


def run_benchmark_hnswlib_build(X, args):
	args.efs = max(K, args.efs)
	n = X.shape[0]
	dim = X.shape[1]
	print(f"[build] Creating HNSW(M={args.m}, efc={args.efc}, efs={args.efs})")
	hnsw_index = hnswlib.Index(space='l2', dim=dim)
	hnsw_index.init_index(max_elements=n, ef_construction=args.efc, M=args.m, random_seed=args.seed)
	ids = np.arange(n)
	t0 = time.perf_counter()
	hnsw_index.add_items(X, ids, num_threads=1)
	build_latency = time.perf_counter() - t0
	hnsw_index.set_ef(args.efs)
	hnsw_index.set_num_threads(1)
	print(f"[build] Done in {build_latency:.3f}s.")
	return build_latency, hnsw_index


def run_benchmark_hnswlib_search(hnsw_index, Q, GT, args, build_latency, N, dim):
	print(f"[search] K={K}")
	# Queries
	nq_total = min(args.max_queries, Q.shape[0])
	rng = np.random.default_rng(args.seed)
	idxs = np.arange(Q.shape[0])
	if args.sample:
		idxs = rng.choice(idxs, size=nq_total, replace=False)
	else:
		idxs = idxs[:nq_total]
	queries = np.ascontiguousarray(Q[idxs], dtype=np.float32)

	preds = np.empty((nq_total, K), dtype=np.int64)
	# warm up

	hnsw_index.knn_query(queries[0], k=K)
	print(f"[search] Running {nq_total} queries @ top-{K}...")

	t1 = time.perf_counter()
	query_latencies = []
	for i, v in enumerate(queries, start=0):
		q0 = time.perf_counter()
		labels, _ = hnsw_index.knn_query(v, k=K)
		q1 = time.perf_counter()
		labels = labels[0]
		query_latencies.append(q1 - q0)
		if len(labels) < K:
			print("returned results is less than K")
			labels = list(labels) + [-1] * (K - len(labels))
		preds[i, :] = labels[:K]
		print(i, end='\r')
	t2 = time.perf_counter()

	search_wall = t2 - t1
	query_latencies = np.array(query_latencies)
	avg_latency = np.mean(query_latencies)
	p50_latency = np.percentile(query_latencies, 50)
	p95_latency = np.percentile(query_latencies, 95)
	p99_latency = np.percentile(query_latencies, 99)
	total_q_time = np.sum(query_latencies)
	qps = nq_total / total_q_time if total_q_time > 0 else float("inf")


	# Recalls
	recalls = compute_recalls(preds, GT[idxs], K)

	# Aggregate results
	results = {
		"vectors": N,
		"dim": dim,
		"queries": int(nq_total),
		"params": {"M": args.m, "ef_construction": args.efc, "ef_search": args.efs, "seed": args.seed},
		"build_latency": build_latency,
		"search_avg_latency": avg_latency,
		"search_p50_latency": p50_latency,
		"search_p95_latency": p95_latency,
		"search_p99_latency": p99_latency,
		"qps": qps,                                   # queries per second (measured on per-call time)
		"search_wall_time": search_wall,              # total wall time (s) around search loop
	}
	results.update(recalls)

	return results

def run_benchmark_faiss_build(X, args):
	args.efs = max(K, args.efs)
	n = X.shape[0]
	dim = X.shape[1]

	print(f"[build] Creating FAISS HNSW(M={args.m}, efc={args.efc}, efs={args.efs})")

	index = faiss.IndexHNSWFlat(dim, args.m, faiss.METRIC_L2)
	index.hnsw.efConstruction = args.efc
	faiss.omp_set_num_threads(1)
	X = np.ascontiguousarray(X, dtype=np.float32)

	t0 = time.perf_counter()
	index.add(X)
	build_latency = time.perf_counter() - t0

	index.hnsw.efSearch = args.efs
	faiss.omp_set_num_threads(1)
	print(f"[build] Done in {build_latency:.3f}s.")
	return index, build_latency


def run_benchmark_faiss_search(index, Q, GT, args, build_latency, N, dim):
	print(f"[search] K={K}")

	nq_total = min(args.max_queries, Q.shape[0])
	rng = np.random.default_rng(args.seed)
	idxs = np.arange(Q.shape[0])

	if args.sample:
		idxs = rng.choice(idxs, size=nq_total, replace=False)
	else:
		idxs = idxs[:nq_total]

	queries = Q[idxs].astype(np.float32)
	preds = np.empty((nq_total, K), dtype=np.int64)

	index.search(queries[0:1], K)

	print(f"[search] Running {nq_total} queries @ top-{K}...")
	t1 = time.perf_counter()
	query_latencies = []
	for i in range(nq_total):
		q0 = time.perf_counter()
		_, labels = index.search(queries[i:i+1], K)
		q1 = time.perf_counter()
		query_latencies.append(q1 - q0)
		labels = labels[0]
		if len(labels) < K:
			print("returned results is less than K")
			labels = list(labels) + [-1] * (K - len(labels))

		preds[i, :] = labels[:K]
		print(i, end='\r')

	t2 = time.perf_counter()

	search_wall = t2 - t1
	query_latencies = np.array(query_latencies)
	avg_latency = np.mean(query_latencies)
	p50_latency = np.percentile(query_latencies, 50)
	p95_latency = np.percentile(query_latencies, 95)
	p99_latency = np.percentile(query_latencies, 99)
	total_q_time = np.sum(query_latencies)
	qps = nq_total / total_q_time if total_q_time > 0 else float("inf")

	recalls = compute_recalls(preds, GT[idxs], K)

	results = {
		"vectors": N,
		"dim": dim,
		"queries": int(nq_total),
		"params": {"M": args.m, "ef_construction": args.efc, "ef_search": args.efs, "seed": args.seed},
		"build_latency": build_latency,
		"search_avg_latency": avg_latency,
		"search_p50_latency": p50_latency,
		"search_p95_latency": p95_latency,
		"search_p99_latency": p99_latency,
		"qps": qps,
		"search_wall_time": search_wall,
	}
	results.update(recalls)

	return results

def run_benchmark_lancedb_build(X, args):
	args.efs = max(K, args.efs)
	print(f"[build] Creating lance index(dim=128, M={args.m}, seed={args.seed}, efc={args.efc}, efs={args.efs})")
	db = lancedb.connect("./results/.lancedb")
	data = [{"id": i, "vector": X[i].tolist()} for i in range(X.shape[0])]
	t0 = time.perf_counter()
	table = db.create_table("lance_bench", data=data, mode="overwrite")
	# Single IVF partition => one HNSW graph over SQ8 codes, same M / efc as the others.
	table.create_index(
		metric="l2",
		index_type="IVF_HNSW_SQ",
		num_partitions=1,
		m=args.m,
		ef_construction=args.efc,
	)
	build_latency = time.perf_counter() - t0
	print(f"[build] Done in {build_latency:.3f}s.")
	return build_latency


def run_benchmark_lancedb_search(Q, GT, args, build_latency, N, dim):
	print(f"[search] K={K}")
	db = lancedb.connect("./results/.lancedb")
	table = db.open_table("lance_bench")
	# Queries
	nq_total = min(args.max_queries, Q.shape[0])
	rng = np.random.default_rng(args.seed)
	idxs = np.arange(Q.shape[0])
	if args.sample:
		idxs = rng.choice(idxs, size=nq_total, replace=False)
	else:
		idxs = idxs[:nq_total]
	queries = Q[idxs].tolist()

	preds = np.empty((nq_total, K), dtype=np.int64)

	def lance_query(v):
		q = table.search(v).nprobes(1).limit(K)
		if hasattr(q, "ef"):
			q = q.ef(args.efs)
		return q.select(["id"]).to_list()

	lance_query(queries[0])
	print(f"[search] Running {nq_total} queries @ top-{K}...")
	t1 = time.perf_counter()
	query_latencies = []
	for i, v in enumerate(queries, start=0):
		q0 = time.perf_counter()
		labels = lance_query(v)
		q1 = time.perf_counter()
		query_latencies.append(q1 - q0)
		labels = [x["id"] for x in labels]
		if len(labels) < K:
			labels = list(labels) + [-1] * (K - len(labels))
		preds[i, :] = np.asarray(labels[:K], dtype=np.int64)
		print(i, end='\r')
	t2 = time.perf_counter()

	search_wall = t2 - t1
	query_latencies = np.array(query_latencies)
	avg_latency = np.mean(query_latencies)
	p50_latency = np.percentile(query_latencies, 50)
	p95_latency = np.percentile(query_latencies, 95)
	p99_latency = np.percentile(query_latencies, 99)
	total_q_time = np.sum(query_latencies)
	qps = nq_total / total_q_time if total_q_time > 0 else float("inf")

	recalls = compute_recalls(preds, GT[idxs], K)

	results = {
		"vectors": N,
		"dim": dim,
		"queries": int(nq_total),
		"params": {
			"M": args.m, 
			"ef_construction": args.efc, 
			"ef_search": args.efs, 
			"seed": args.seed
		},
		"build_latency": build_latency,
		"search_avg_latency": avg_latency,
		"search_p50_latency": p50_latency,
		"search_p95_latency": p95_latency,
		"search_p99_latency": p99_latency,
		"qps": qps,
		"search_wall_time": search_wall,
	}
	results.update(recalls)

	return results


def main():
	process = psutil.Process(os.getpid())

	p = argparse.ArgumentParser(description="Benchmark vector databases on ANN datasets")
	p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
	p.add_argument("--dataset", type=str, default="sift-128", 
				   choices=list(DATASETS.keys()),
				   help="Dataset to use for benchmarking")
	p.add_argument("--engine", type=str, default="brinicle")
	p.add_argument("--m", type=int, default=16)
	p.add_argument("--efc", type=int, default=200, help="ef_construction")
	p.add_argument("--efs", type=int, default=64, help="ef_search")
	p.add_argument("--max-queries", type=int, default=10000)
	p.add_argument("--sample", action="store_true", help="randomly sample queries instead of first N")
	p.add_argument("--seed", type=int, default=123)
	p.add_argument("--brinicle-lib", type=str, default=None, help="Path to a specific _brinicle*.so build")
	p.add_argument("--tag", type=str, default="", help="Suffix for the result filename (e.g. old / new)")
	args = p.parse_args()

	lib_info = {}
	if args.engine == "brinicle":
		global VectorEngine
		VectorEngine, lib_info = load_vector_engine(args.brinicle_lib)
		print(f"[brinicle] {lib_info}")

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
	print("[engine] ", args.engine)

	if args.engine == "hnswlib":
		build_latency, hnsw_index = run_benchmark_hnswlib_build(X, args)
	elif args.engine == "brinicle":
		build_latency = run_benchmark_brinicle_build(X, args)
	elif args.engine == "faiss":
		faiss_index, build_latency = run_benchmark_faiss_build(X, args)
	elif args.engine == "lancedb":
		build_latency = run_benchmark_lancedb_build(X, args)
	else:
		raise Exception("engine name does not exist")
	N, dim = X.shape[0], X.shape[1]
	del X

	batch_results = None
	try_size = 10
	for _ in range(try_size):
		if args.engine == "hnswlib":
			results = run_benchmark_hnswlib_search(hnsw_index, Q, GT, args, build_latency, N, dim)
		elif args.engine == "brinicle":
			results = run_benchmark_brinicle_search(Q, GT, args, build_latency, N, dim)
		elif args.engine == "faiss":
			results = run_benchmark_faiss_search(faiss_index, Q, GT, args, build_latency, N, dim)
		elif args.engine == "lancedb":
			results = run_benchmark_lancedb_search(Q, GT, args, build_latency, N, dim)
		else:
			raise Exception("engine name does not exist")

		if batch_results:
			batch_results["search_avg_latency"] += results["search_avg_latency"]
			batch_results["qps"] += results["qps"]
			batch_results["search_wall_time"] += results["search_wall_time"]
			batch_results["search_p50_latency"] += results["search_p50_latency"]
			batch_results["search_p95_latency"] += results["search_p95_latency"]
			batch_results["search_p99_latency"] += results["search_p99_latency"]
		else:
			batch_results = results

	batch_results["search_avg_latency"] /= try_size
	batch_results["qps"] /= try_size
	batch_results["search_wall_time"] /= try_size
	batch_results["search_p50_latency"] /= try_size
	batch_results["search_p95_latency"] /= try_size
	batch_results["search_p99_latency"] /= try_size

	output_dir = RESULTS_DIR / "inproc_single"
	output_dir.mkdir(parents=True, exist_ok=True)
	tag = f"_{args.tag}" if args.tag else ""
	json_path = output_dir / f"engine_{args.engine}_{args.dataset}_{args.m}m_{args.efc}efc_{args.efs}efs{tag}.json"
	import faiss as _f, hnswlib as _h
	from importlib.metadata import version as _v
	output_data = {
		"engine": args.engine, "dataset": args.dataset, "tag": args.tag,
		"versions": {"faiss": _f.__version__, "hnswlib": _v("hnswlib")},
		"lib": lib_info,
		"results": batch_results,
	}
	with open(json_path, "w") as f:
		json.dump(output_data, f, indent=4)
	print(f"[save] Results saved to {json_path}")
	print(json.dumps(batch_results, indent=2))


if __name__ == "__main__":
	main()