"""Shared dataset loading, query selection and recall computation.

Every benchmark script uses these helpers so all engines see the same data,
the same query subset and the same recall definition.
"""
import os
import urllib.request
from pathlib import Path

import h5py
import numpy as np

DATASETS = {
	"sift-128": {
		"url": "https://ann-benchmarks.com/sift-128-euclidean.hdf5",
		"filename": "sift-128-euclidean.hdf5",
	},
	"fashion-mnist-784": {
		"url": "http://ann-benchmarks.com/fashion-mnist-784-euclidean.hdf5",
		"filename": "fashion-mnist-784-euclidean.hdf5",
	},
	"mnist-784": {
		"url": "http://ann-benchmarks.com/mnist-784-euclidean.hdf5",
		"filename": "mnist-784-euclidean.hdf5",
	},
	"gist-960": {
		"url": "https://ann-benchmarks.com/gist-960-euclidean.hdf5",
		"filename": "gist-960-euclidean.hdf5",
	},
	# Cosine datasets, L2-normalised (L2 order == cosine order); built locally by
	# tools/prepare_datasets.py, so they have no download URL.
	"glove-100": {
		"url": None,
		"filename": "glove-100-angular-normalized.hdf5",
		"prepare": "python tools/prepare_datasets.py glove-100",
	},
	"cohere-768": {
		"url": None,
		"filename": "cohere-768-1m-normalized.hdf5",
		"prepare": "python tools/prepare_datasets.py cohere-768",
	},
}

DEFAULT_DATA_DIR = Path("./data")
RESULTS_DIR = Path(os.environ.get("BENCH_RESULTS_DIR", "./results"))  # override for scratch runs

K = 10


def download_if_needed(url: str, dst_path: Path):
	dst_path.parent.mkdir(parents=True, exist_ok=True)
	if dst_path.exists():
		print(f"[download] Found existing: {dst_path}")
		return
	if not url:
		cmd = next((c["prepare"] for c in DATASETS.values()
		            if c["filename"] == dst_path.name and c.get("prepare")), None)
		raise FileNotFoundError(f"{dst_path} is missing" + (f"; create it with: {cmd}" if cmd else ""))
	print(f"[download] Downloading {url} -> {dst_path}")
	tmp = dst_path.with_suffix(".part")
	urllib.request.urlretrieve(url, tmp)
	tmp.replace(dst_path)
	print(f"[download] Done: {dst_path}")


def dataset_path(name: str, data_dir: Path = DEFAULT_DATA_DIR) -> Path:
	"""Return the local HDF5 path for a dataset, downloading it if missing."""
	cfg = DATASETS[name]
	data_dir.mkdir(parents=True, exist_ok=True)
	h5_path = data_dir / cfg["filename"]
	download_if_needed(cfg["url"], h5_path)
	return h5_path


def load_arrays(h5_path: Path):
	with h5py.File(h5_path, "r") as src:
		X = np.array(src["train"], dtype=np.float32)
		Q = np.array(src["test"], dtype=np.float32)
		GT = np.array(src["neighbors"], dtype=np.int32)
	return X, Q, GT


def compute_recalls(pred_ids: np.ndarray, gt_top100: np.ndarray, K: int):
	nq = gt_top100.shape[0]
	hits = 0
	for i in range(nq):
		a = pred_ids[i, :K]
		b = gt_top100[i, :K]
		hits += len(set(a.tolist()) & set(b.tolist()))
	return {f"recall@{K}": hits / (nq * K)}


def prepare_queries(Q, args):
	"""First N queries (or a seeded random sample with --sample)."""
	nq_total = min(args.max_queries, Q.shape[0])
	rng = np.random.default_rng(args.seed)
	idxs = np.arange(Q.shape[0])
	if args.sample:
		idxs = rng.choice(idxs, size=nq_total, replace=False)
	else:
		idxs = idxs[:nq_total]
	queries = np.ascontiguousarray(Q[idxs], dtype=np.float32)
	return queries, idxs
