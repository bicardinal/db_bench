"""Download and prepare cosine-similarity datasets for the benchmarks.

    python tools/prepare_datasets.py glove-100      # 1.18M x 100, GloVe (ann-benchmarks)
    python tools/prepare_datasets.py cohere-768     # 1M x 768, Cohere Wikipedia (VectorDBBench)
    python tools/prepare_datasets.py glove-100 cohere-768

Writes data/<name>.hdf5 in the same layout as the ann-benchmarks files the benchmarks
already read (train, test, neighbors, distances), so `--dataset glove-100` works with
every benchmark script.

Both datasets are cosine-similarity data. The benchmarks use L2 for every database, so
the vectors are L2-normalised here: on unit vectors, L2 distance ranks neighbours in
exactly the same order as cosine distance, and every database runs the same code path.
Ground truth (top-100) is recomputed exactly with FAISS over the normalised vectors.

Downloads resume if interrupted. The raw download is deleted after conversion unless
--keep-raw is given. Requires numpy, h5py, faiss and (for cohere-768) pyarrow.
"""
import argparse
import os
import shutil
import sys
import time
import urllib.request
from pathlib import Path

import h5py
import numpy as np

K_GT = 100

SOURCES = {
	"glove-100": {
		"files": {"raw.hdf5": "https://ann-benchmarks.com/glove-100-angular.hdf5"},
		"out": "glove-100-angular-normalized.hdf5",
		"approx_gb": 0.5,
	},
	"cohere-768": {
		"files": {
			"train.parquet": "https://assets.zilliz.com/benchmark/cohere_medium_1m/train.parquet",
			"test.parquet": "https://assets.zilliz.com/benchmark/cohere_medium_1m/test.parquet",
		},
		"out": "cohere-768-1m-normalized.hdf5",
		"approx_gb": 3.2,
	},
}


def download(url: str, dst: Path):
	"""Stream url to dst, resuming a partial .part file if one exists."""
	if dst.exists():
		print(f"[download] found {dst}")
		return
	part = dst.with_name(dst.name + ".part")
	have = part.stat().st_size if part.exists() else 0
	req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
	with urllib.request.urlopen(req, timeout=60) as resp:
		if have and resp.status != 206:  # server ignored the range: start over
			have = 0
		total = have + int(resp.headers.get("Content-Length", 0))
		mode = "ab" if have else "wb"
		print(f"[download] {url} -> {dst} ({total / 1e9:.2f} GB{', resuming' if have else ''})")
		done, t0, last = have, time.time(), 0.0
		with open(part, mode) as f:
			while chunk := resp.read(1 << 20):
				f.write(chunk)
				done += len(chunk)
				now = time.time()
				if now - last > 2:
					rate = (done - have) / max(now - t0, 1e-6) / 1e6
					pct = 100 * done / total if total else 0
					print(f"\r[download] {done / 1e9:.2f}/{total / 1e9:.2f} GB ({pct:.0f}%) {rate:.1f} MB/s", end="", flush=True)
					last = now
	print()
	part.replace(dst)


def normalize(a: np.ndarray) -> np.ndarray:
	a = np.ascontiguousarray(a, dtype=np.float32)
	n = np.linalg.norm(a, axis=1, keepdims=True)
	zero = int((n == 0).sum())
	if zero:
		print(f"[prepare] {zero} zero vectors left as-is")
	n[n == 0] = 1.0
	return a / n


def exact_ground_truth(X: np.ndarray, Q: np.ndarray, k: int):
	import faiss
	print(f"[gt] exact top-{k}: {Q.shape[0]} queries over {X.shape[0]} vectors (dim {X.shape[1]})")
	t0 = time.time()
	index = faiss.IndexFlatL2(X.shape[1])
	index.add(X)
	D, I = index.search(Q, k)
	print(f"[gt] done in {time.time() - t0:.1f}s")
	return I.astype(np.int32), np.sqrt(np.maximum(D, 0)).astype(np.float32)


def load_glove(raw_dir: Path):
	with h5py.File(raw_dir / "raw.hdf5", "r") as f:
		return np.array(f["train"], dtype=np.float32), np.array(f["test"], dtype=np.float32)


def load_cohere(raw_dir: Path):
	import pyarrow.parquet as pq

	def read(path: Path) -> np.ndarray:
		pf = pq.ParquetFile(path)
		col = "emb" if "emb" in pf.schema_arrow.names else pf.schema_arrow.names[-1]
		dim = None
		out, row = None, 0
		for batch in pf.iter_batches(columns=[col], batch_size=50_000):
			arr = batch.column(0)
			flat = np.asarray(arr.flatten() if hasattr(arr, "flatten") else arr.values, dtype=np.float32)
			if dim is None:
				dim = len(arr[0])
				out = np.empty((pf.metadata.num_rows, dim), dtype=np.float32)
			n = len(arr)
			out[row:row + n] = flat.reshape(n, dim)
			row += n
			print(f"\r[read] {path.name}: {row}/{pf.metadata.num_rows}", end="", flush=True)
		print()
		return out

	return read(raw_dir / "train.parquet"), read(raw_dir / "test.parquet")


LOADERS = {"glove-100": load_glove, "cohere-768": load_cohere}


def prepare(name: str, data_dir: Path, keep_raw: bool):
	src = SOURCES[name]
	out = data_dir / src["out"]
	if out.exists():
		print(f"[{name}] already prepared: {out}")
		return
	raw_dir = data_dir / f"{name}.raw"
	raw_dir.mkdir(parents=True, exist_ok=True)
	need = src["approx_gb"] * 2.2
	free = shutil.disk_usage(data_dir).free / 1e9
	if free < need:
		sys.exit(f"[{name}] needs about {need:.1f} GB free in {data_dir}, only {free:.1f} GB available")

	for fname, url in src["files"].items():
		download(url, raw_dir / fname)

	X, Q = LOADERS[name](raw_dir)
	print(f"[{name}] train {X.shape}, test {Q.shape}; normalising")
	X, Q = normalize(X), normalize(Q)
	I, D = exact_ground_truth(X, Q, K_GT)

	tmp = out.with_name(out.name + ".part")
	with h5py.File(tmp, "w") as f:
		f.create_dataset("train", data=X)
		f.create_dataset("test", data=Q)
		f.create_dataset("neighbors", data=I)
		f.create_dataset("distances", data=D)
		f.attrs["distance"] = "euclidean"
		f.attrs["note"] = "L2-normalised cosine dataset; L2 order == cosine order"
		f.attrs["source"] = ", ".join(src["files"].values())
	tmp.replace(out)
	print(f"[{name}] wrote {out} ({out.stat().st_size / 1e9:.2f} GB)")

	if not keep_raw:
		shutil.rmtree(raw_dir)
		print(f"[{name}] removed raw download {raw_dir}")


def main():
	p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	p.add_argument("datasets", nargs="+", choices=list(SOURCES))
	p.add_argument("--data-dir", type=Path, default=Path("./data"))
	p.add_argument("--keep-raw", action="store_true", help="Keep the downloaded source files")
	args = p.parse_args()
	for name in args.datasets:
		prepare(name, args.data_dir, args.keep_raw)


if __name__ == "__main__":
	main()
