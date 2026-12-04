"""Run-environment helpers shared by the server benchmarks.

- container_info(): records the image and CPU/memory limits of the measured
  container into every result file, so unequal limits are visible.
- start_monitor(): cgroup memory monitor that degrades gracefully (e.g. for
  embedded engines that have no container).
- exact_ground_truth(): exact top-K for the delete scenario, computed over the
  vectors that remain after deletion.
"""
import json
import os
import subprocess

import numpy as np

from common.memory_inspect import CgroupMemoryMonitor

# The DB servers run on this machine; keep their traffic off any system proxy
# (gRPC clients honour https_proxy even for localhost).
for _var in ("no_proxy", "NO_PROXY"):
	_cur = [h for h in os.environ.get(_var, "").split(",") if h]
	os.environ[_var] = ",".join(_cur + [h for h in ("localhost", "127.0.0.1", "0.0.0.0") if h not in _cur])

CONTAINER_NAMES = {
	"qdrant": "qdrant_bench",
	"chroma": "chroma_bench",
	"weaviate": "weaviate_bench",
	"milvus": "milvus-standalone",
	"brinicle": "brinicle_container",
}


def container_name_for(db: str) -> str:
	return CONTAINER_NAMES.get(db, f"{db}_bench")


def container_info(name: str):
	try:
		out = subprocess.run(
			["docker", "inspect", name], capture_output=True, text=True, timeout=15, check=True
		).stdout
		c = json.loads(out)[0]
		hc = c.get("HostConfig", {})
		nano = hc.get("NanoCpus") or 0
		quota, period = hc.get("CpuQuota") or 0, hc.get("CpuPeriod") or 0
		cpus = nano / 1e9 if nano else (quota / period if quota and period else None)
		mem = hc.get("Memory") or 0
		return {
			"container": name,
			"image": c.get("Config", {}).get("Image"),
			"image_id": c.get("Image"),
			"cpus_limit": cpus,
			"mem_limit_mb": mem / (1024 * 1024) if mem else None,
			"cpuset": hc.get("CpusetCpus") or None,
			"container_id": c.get("Id"),
			"started_at": c.get("State", {}).get("StartedAt"),
		}
	except Exception as e:
		return {"container": name, "error": str(e)}


def start_monitor(container_name: str):
	try:
		return CgroupMemoryMonitor(container_name=container_name, interval_s=0.01).start()
	except Exception as e:
		print(f"[mem] monitor unavailable for '{container_name}': {e}")
		return None


def exact_ground_truth(X_kept: np.ndarray, Q: np.ndarray, k: int) -> np.ndarray:
	"""Exact L2 top-k of Q over X_kept. Row ids are positions in X_kept."""
	import faiss
	index = faiss.IndexFlatL2(X_kept.shape[1])
	index.add(np.ascontiguousarray(X_kept, dtype=np.float32))
	_, I = index.search(np.ascontiguousarray(Q, dtype=np.float32), k)
	return I.astype(np.int32)


def delete_cutoff(n: int) -> int:
	"""The delete scenario removes ids [cutoff, n)."""
	return int(0.9 * n)


def wait_qdrant_indexed(client, name, expected_points=None, poll_s=0.5, timeout_s=3600):
	"""Block until the collection is green AND every vector is in an HNSW index.

	`upload_collection(wait=True)` only waits for points to be written; the HNSW
	graph is built afterwards by the optimizer. Returns the final collection info.
	"""
	import time
	t0 = time.perf_counter()
	while True:
		info = client.get_collection(collection_name=name)
		status = str(getattr(info, "status", "")).lower()
		points = getattr(info, "points_count", None) or 0
		indexed = getattr(info, "indexed_vectors_count", None) or 0
		enough = points >= expected_points if expected_points else points > 0
		if status.endswith("green") and enough and indexed >= points:
			return info
		if time.perf_counter() - t0 > timeout_s:
			print(f"[qdrant] wait_indexed: timeout (status={status}, indexed={indexed}/{points})")
			return info
		time.sleep(poll_s)


# --- Build once, search many -------------------------------------------------
# server_single builds the index and writes a build record; server_batch --reuse-index
# searches that same index (same running container) and reports the recorded build.

def build_record_path(args):
	from common.datasets import RESULTS_DIR
	name = f"{args.db}_{args.dataset}_{args.m}m_{args.efc}efc"
	if getattr(args, "delete", False):
		name += "_delete"
	if getattr(args, "tag", ""):
		name += f"_{args.tag}"
	return RESULTS_DIR / "builds" / f"{name}.json"


def save_build_record(args, env_info, build_latency, build_peak_mb, build_mem_report):
	path = build_record_path(args)
	path.parent.mkdir(parents=True, exist_ok=True)
	rec = {
		"database": args.db, "dataset": args.dataset, "m": args.m,
		"ef_construction": args.efc, "ef_search": args.efs,
		"delete": bool(getattr(args, "delete", False)),
		"build_latency": build_latency,
		"build_mem_peak_mb": build_peak_mb,
		"build_mem_report_mb": build_mem_report,
		"engine_info": args.engine_info,
		"environment": env_info,
	}
	with open(path, "w") as f:
		json.dump(rec, f, indent=4)
	print(f"[build] record saved to {path}")


def load_build_record(args, env_info):
	"""Return the record of the index currently in the container, or raise."""
	path = build_record_path(args)
	if not path.exists():
		raise RuntimeError(f"--reuse-index: no build record at {path}; run server_single first")
	rec = json.load(open(path))
	built_in = rec.get("environment", {}).get("container_id")
	if not built_in or built_in != env_info.get("container_id"):
		raise RuntimeError(
			f"--reuse-index: {path} was built in container {str(built_in)[:12]}, "
			f"but {env_info.get('container')} is now {str(env_info.get('container_id'))[:12]}"
		)
	if rec.get("ef_search") != args.efs:
		raise RuntimeError(f"--reuse-index: index built with efs={rec.get('ef_search')}, asked for {args.efs}")
	print(f"[build] reusing index from {path} (built in {rec['build_latency']:.3f}s)")
	return rec
