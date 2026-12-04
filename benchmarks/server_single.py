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

from pathlib import Path

from common.brinicle_client import BrinicleClient
from common.memory_inspect import CgroupMemoryMonitor
try:
	import lancedb
except ModuleNotFoundError:
	lancedb = None  # only needed for --engine/--db lancedb

import pymilvus

import chromadb

import weaviate
import weaviate.classes.config as wvc
from weaviate.util import generate_uuid5

from qdrant_client.models import Distance, VectorParams, HnswConfigDiff, SearchParams
from qdrant_client import QdrantClient, models
from common.runtime import (
	save_build_record,
	container_name_for, container_info, start_monitor, exact_ground_truth,
	delete_cutoff, wait_qdrant_indexed,
)
from common.datasets import (
    DATASETS, DEFAULT_DATA_DIR, RESULTS_DIR, K,
    download_if_needed, load_arrays, compute_recalls, prepare_queries,
)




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


def run_benchmark_brinicle_search(Q, GT, args, build_latency, N, dim):
	print(f"[search] K={K}")
	idx_name = "brinicle_bench"
	client = BrinicleClient()
	client.load_index(idx_name)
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
	labels = client.search(idx_name, queries[0], k=K, efs=args.efs)
	print(f"[search] Running {nq_total} queries @ top-{K}...")
	t1 = time.perf_counter()
	query_latencies = []
	for i, v in enumerate(queries, start=0):
		q0 = time.perf_counter()
		labels = client.search(idx_name, v, k=K, efs=args.efs)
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
		"qps": qps,
		"search_wall_time": search_wall,
	}
	results.update(recalls)

	return results


def run_benchmark_qdrant_build(X, args):
	"""
	$ docker run -p 6333:6333 qdrant/qdrant
	"""
	args.efs = max(K, args.efs)
	storage = "on-disk" if args.qdrant_on_disk else "in-memory"
	print(f"[build] Creating QdrantANN(M={args.m}, efc={args.efc}, efs={args.efs}) [gRPC, {storage}, segments={args.qdrant_segments}]")
	client = QdrantClient(host="localhost", grpc_port=6334, prefer_grpc=True, timeout=600)
	if client.collection_exists(collection_name="bench"):
		client.delete_collection(collection_name="bench")

	# One segment = one HNSW graph, like every other engine here. Qdrant's default
	# (one segment per CPU, results merged) raises recall at a fixed ef.
	client.create_collection(
		collection_name="bench",
		vectors_config=VectorParams(size=X.shape[1], distance=Distance.EUCLID, on_disk=args.qdrant_on_disk),
		hnsw_config=HnswConfigDiff(m=args.m, ef_construct=args.efc, on_disk=args.qdrant_on_disk),
		optimizers_config=models.OptimizersConfigDiff(default_segment_number=max(1, args.qdrant_segments)),
	)
	ids = list(range(X.shape[0]))
	t0 = time.perf_counter()
	client.upload_collection(
		collection_name="bench",
		vectors=X,
		ids=list(range(X.shape[0])),
		parallel=4,
		batch_size=1024,
		wait=True,
	)
	# Build time includes the background HNSW optimization, like brinicle's finalize().
	info = wait_qdrant_indexed(client, "bench", expected_points=X.shape[0])
	build_latency = time.perf_counter() - t0
	args.engine_info = {
		"segments_count": getattr(info, "segments_count", None),
		"indexed_vectors_count": getattr(info, "indexed_vectors_count", None),
		"points_count": getattr(info, "points_count", None),
		"on_disk": args.qdrant_on_disk,
		"transport": "grpc",
	}
	print(f"[build] Done in {build_latency:.3f}s (indexed). {args.engine_info}")
	if args.delete:
		to_remove = ids[delete_cutoff(len(ids)):]
		client.delete(
			collection_name="bench",
			points_selector=to_remove,
		)
		print(f"[delete] Deleted 10% of data from the index")
	return build_latency


def run_benchmark_qdrant_search(Q, GT, args, build_latency, N, dim):
	print(f"[search] K={K}")
	client = QdrantClient(host="localhost", grpc_port=6334, prefer_grpc=True, timeout=600)
	nq_total = min(args.max_queries, Q.shape[0])
	rng = np.random.default_rng(args.seed)
	idxs = np.arange(Q.shape[0])
	if args.sample:
		idxs = rng.choice(idxs, size=nq_total, replace=False)
	else:
		idxs = idxs[:nq_total]
	queries = Q[idxs].tolist()

	preds = np.empty((nq_total, K), dtype=np.int64)
	client.query_points(
		collection_name="bench",
		query=queries[0],
		search_params=SearchParams(hnsw_ef=args.efs, exact=False),
		limit=K,
		with_payload=False,
		with_vectors=False,
	)
	print(f"[search] Running {nq_total} queries @ top-{K}...")

	t1 = time.perf_counter()
	query_latencies = []
	for i, v in enumerate(queries, start=0):
		q0 = time.perf_counter()
		labels = client.query_points(
			collection_name="bench",
			query=v,
			search_params=SearchParams(hnsw_ef=args.efs, exact=False),
			limit=K,
			with_payload=False,
			with_vectors=False,
		).points
		q1 = time.perf_counter()
		query_latencies.append(q1 - q0)
		labels = np.asarray(
			[int(p.id) for p in labels],
			dtype=np.int64
		)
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
		"qps": qps,
		"search_wall_time": search_wall,
	}
	results.update(recalls)

	return results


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


def run_benchmark_chroma_search(Q, GT, args, build_latency, N, dim):
	print(f"[search] K={K}")
	client = chromadb.HttpClient(host="localhost", port=8000)
	collection = client.get_collection("bench")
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
	collection.query(
		query_embeddings=[queries[0]],
		n_results=K,
		include=["distances"],
	)
	print(f"[search] Running {nq_total} queries @ top-{K}...")

	t1 = time.perf_counter()
	query_latencies = []
	for i, v in enumerate(queries, start=0):
		q0 = time.perf_counter()
		results = collection.query(
			query_embeddings=[v],
			n_results=K,
			include=["distances"],
		)
		q1 = time.perf_counter()
		query_latencies.append(q1 - q0)
		labels = np.asarray(
			[int(id_str) for id_str in results['ids'][0]],
			dtype=np.int64
		)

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
		"qps": qps,
		"search_wall_time": search_wall,
	}
	results.update(recalls)
	return results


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

def run_benchmark_weaviate_search(Q, GT, args, build_latency, N, dim):
	client = weaviate.connect_to_local()
	try:
		collection = client.collections.get("Bench")
		nq_total = min(args.max_queries, Q.shape[0])
		rng = np.random.default_rng(args.seed)
		idxs = np.arange(Q.shape[0])
		if args.sample:
			idxs = rng.choice(idxs, size=nq_total, replace=False)
		else:
			idxs = idxs[:nq_total]

		queries = Q[idxs].tolist()
		preds = np.empty((nq_total, K), dtype=np.int64)

		collection.query.near_vector(
			near_vector=queries[0],
			limit=K
		)

		print(f"[search] Running {nq_total} queries @ top-{K}...")

		t1 = time.perf_counter()
		total_q_time = 0.0
		query_latencies = []
		for i, v in enumerate(queries):
			q0 = time.perf_counter()
			response = collection.query.near_vector(
				near_vector=v,
				limit=K,
				return_properties=["original_id"]
			)
			q1 = time.perf_counter()
			query_latencies.append(q1 - q0)
			labels = [obj.properties["original_id"] for obj in response.objects]
			if len(labels) < K:
				labels = list(labels) + [-1] * (K - len(labels))

			preds[i, :] = np.asarray(labels[:K], dtype=np.int64)
			print(f"{i}", end='\r')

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
	finally:
		client.close()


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
		# token=TOKEN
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
	# Seal all segments so the index covers every row (unflushed rows are searched
	# by brute force / an interim index otherwise).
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


def run_benchmark_milvus_search(Q, GT, args, build_latency, N, dim):
	pymilvus.connections.connect("default", host="localhost", port="19530")
	collection = pymilvus.Collection("bench_milvus")
	collection.load()
	nq_total = min(args.max_queries, Q.shape[0])
	rng = np.random.default_rng(args.seed)
	idxs = np.arange(Q.shape[0])
	if args.sample:
		idxs = rng.choice(idxs, size=nq_total, replace=False)
	else:
		idxs = idxs[:nq_total]

	queries = Q[idxs].tolist()
	preds = np.empty((nq_total, K), dtype=np.int64)

	search_params = {"metric_type": "L2", "params": {"ef": args.efs}}
	# After deletes, Strong consistency guarantees the deletes are visible (default is Bounded).
	extra = {"consistency_level": "Strong"} if args.delete else {}

	collection.search(
		data=[queries[0]], 
		anns_field="embedding", 
		param=search_params, 
		limit=K,
		**extra,
	)

	print(f"[search] Running {nq_total} queries @ top-{K}...")
	t1 = time.perf_counter()

	query_latencies = []
	for i, v in enumerate(queries):
		q0 = time.perf_counter()
		res = collection.search(
			data=[v], 
			anns_field="embedding", 
			param=search_params, 
			limit=K,
			**extra,
		)
		q1 = time.perf_counter()
		query_latencies.append(q1 - q0)

		labels = [hit.id for hit in res[0]]

		if len(labels) < K:
			labels = labels + [-1] * (K - len(labels))

		preds[i, :] = np.asarray(labels[:K], dtype=np.int64)
		print(f"Query {i+1}/{nq_total}", end='\r')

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
	collection.release()
	return results


def run_benchmark_lancedb_build(X, args):
	args.efs = max(K, args.efs)
	print(f"[build] Creating lance index(dim=128, M={args.m}, seed={args.seed}, efc={args.efc}, efs={args.efs})")
	db = lancedb.connect("./results/.lancedb")
	# Python-side row construction is client overhead, kept outside the timer.
	data = [{"id": i, "vector": X[i].tolist()} for i in range(X.shape[0])]
	t0 = time.perf_counter()
	table = db.create_table("lance_bench", data=data, mode="overwrite")
	# LanceDB has no plain HNSW index. A single IVF partition makes IVF_HNSW_SQ one
	# HNSW graph (over 8-bit SQ codes) with the same M / ef_construction as the others.
	table.create_index(
		metric="l2",
		index_type="IVF_HNSW_SQ",
		num_partitions=1,
		m=args.m,
		ef_construction=args.efc,
	)
	build_latency = time.perf_counter() - t0
	args.engine_info = {"index_type": "IVF_HNSW_SQ", "num_partitions": 1, "quantized": "SQ8",
		"refine_factor": args.lance_refine, "deployment": "embedded"}
	print(f"[build] Done in {build_latency:.3f}s.")
	# TODO: add delete structure here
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
		if args.lance_refine:
			q = q.refine_factor(args.lance_refine)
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
	p.add_argument("--db", type=str, default="brinicle")
	p.add_argument("--m", type=int, default=16)
	p.add_argument("--efc", type=int, default=200, help="ef_construction")
	p.add_argument("--efs", type=int, default=64, help="ef_search")
	p.add_argument("--max-queries", type=int, default=10000)
	p.add_argument("--sample", action="store_true", help="randomly sample queries instead of first N")
	p.add_argument("--delete", action="store_true", help="Intentionally remove 10 percent of the data tail after build")
	p.add_argument("--seed", type=int, default=123)
	p.add_argument("--curve", action="store_true", help="Save under results/server_single/curve (efs sweeps)")
	p.add_argument("--trials", type=int, default=10, help="Search repetitions to average")
	p.add_argument("--tag", type=str, default="", help="Suffix for the result file name (e.g. a brinicle version)")
	p.add_argument("--qdrant-segments", type=int, default=1, help="Qdrant default_segment_number (1 = single HNSW graph)")
	p.add_argument("--qdrant-on-disk", action="store_true", help="Qdrant vectors + HNSW on disk (mmap), closer to brinicle's storage model")
	p.add_argument("--lance-refine", type=int, default=0, help="LanceDB refine_factor (re-rank with full vectors); 0 = off")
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

	if args.delete:
		print(f"[delete] Checking the delete scenario")

	args.engine_info = {}
	container_name = container_name_for(args.db)
	env_info = container_info(container_name) if args.db != "lancedb" else {"deployment": "embedded"}
	print(f"[env] {env_info}")

	mon = start_monitor(container_name) if args.db != "lancedb" else None
	if args.db == "qdrant":
		build_latency = run_benchmark_qdrant_build(X, args)
	elif args.db == "brinicle":
		build_latency = run_benchmark_brinicle_build(X, args)
	elif args.db == "chroma":
		build_latency = run_benchmark_chroma_build(X, args)
	elif args.db == "weaviate":
		build_latency = run_benchmark_weaviate_build(X, args)
	elif args.db == "milvus":
		build_latency = run_benchmark_milvus_build(X, args)
	elif args.db == "lancedb":
		build_latency = run_benchmark_lancedb_build(X, args)
	else:
		raise Exception("db name does not exist")

	build_peak_mb, build_mem_report = None, None
	if mon:
		mon.stop()
		build_peak_mb = mon.peak_bytes / (1024 * 1024)
		build_mem_report = mon.peak_report_mb()
	if args.db != "lancedb":
		save_build_record(args, env_info, build_latency, build_peak_mb, build_mem_report)

	N, dim = X.shape[0], X.shape[1]
	if args.delete:
		# Deleted ids must not count as hits: exact top-K over the remaining 90%.
		cut = delete_cutoff(N)
		print(f"[delete] Recomputing exact ground truth over the {cut} remaining vectors...")
		GT = exact_ground_truth(X[:cut], Q, K)
	del X

	try_size = args.trials
	batch_results = None
	search_peak_sum, search_peak_count, search_report_sum = 0.0, 0, None
	for trial in range(try_size):
		mon = start_monitor(container_name) if args.db != "lancedb" else None
		if args.db == "qdrant":
			results = run_benchmark_qdrant_search(Q, GT, args, build_latency, N, dim)
		elif args.db == "brinicle":
			results = run_benchmark_brinicle_search(Q, GT, args, build_latency, N, dim)
		elif args.db == "chroma":
			results = run_benchmark_chroma_search(Q, GT, args, build_latency, N, dim)
		elif args.db == "weaviate":
			results = run_benchmark_weaviate_search(Q, GT, args, build_latency, N, dim)
		elif args.db == "milvus":
			results = run_benchmark_milvus_search(Q, GT, args, build_latency, N, dim)
		elif args.db == "lancedb":
			results = run_benchmark_lancedb_search(Q, GT, args, build_latency, N, dim)
		else:
			raise Exception("db name does not exist")

		if mon:
			mon.stop()
			search_peak_sum += mon.peak_bytes / (1024 * 1024)
			search_peak_count += 1
			rep_mb = mon.peak_report_mb()
			if search_report_sum is None:
				search_report_sum = dict(rep_mb)
			else:
				for rk in search_report_sum:
					search_report_sum[rk] += rep_mb[rk]

		if batch_results:
			batch_results["search_avg_latency"] += results["search_avg_latency"]
			batch_results["search_p50_latency"] += results["search_p50_latency"]
			batch_results["search_p95_latency"] += results["search_p95_latency"]
			batch_results["search_p99_latency"] += results["search_p99_latency"]
			batch_results["qps"] += results["qps"]
			batch_results["search_wall_time"] += results["search_wall_time"]
			batch_results["recall@10"] += results["recall@10"] # recall changes for each iteration in some dbs
		else:
			batch_results = results
		print("[search] recall: ", results["recall@10"])

	# Average the results
	# *_peak_mb is raw cgroup memory.current (includes page cache, capped by the
	# container limit). The *_report_mb dicts split it into anon / working set / file.
	batch_results["build_mem_peak_mb"] = build_peak_mb
	batch_results["build_mem_report_mb"] = build_mem_report
	batch_results["search_mem_peak_mb_avg"] = (search_peak_sum / search_peak_count) if search_peak_count else None
	batch_results["search_mem_report_mb_avg"] = (
		{rk: v / search_peak_count for rk, v in search_report_sum.items()} if search_report_sum else None
	)
	batch_results["search_avg_latency"] /= try_size
	batch_results["search_p50_latency"] /= try_size
	batch_results["search_p95_latency"] /= try_size
	batch_results["search_p99_latency"] /= try_size
	batch_results["qps"] /= try_size
	batch_results["search_wall_time"] /= try_size
	batch_results["recall@10"] /= try_size

	subdir = "delete" if args.delete else ("curve" if args.curve else "point")
	output_dir = RESULTS_DIR / "server_single" / subdir
	output_dir.mkdir(parents=True, exist_ok=True)

	base_filename = f"dbs_{args.db}_{args.dataset}_{args.m}m_{args.efc}efc_{args.efs}efs"
	if args.tag:
		base_filename += f"_{args.tag}"
	json_path = output_dir / f"{base_filename}.json"

	output_data = {
		"database": args.db,
		"dataset": args.dataset,
		"m": args.m,
		"ef_search": args.efs,
		"ef_construction": args.efc,
		"build_latency": build_latency,
		"build_mem_peak_mb": build_peak_mb,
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