"""Client for the brinicle server (ghcr.io/bicardinal/brinicle; infra: db.sh up brinicle).

Wraps brinicle's own Client (brinicle/client.py, stdlib + numpy only), taken from the
brinicle checkout (BRINICLE_SRC, default ../brinicle) if present, else from
`pip install brinicle`.
"""
import importlib.util
import os
from pathlib import Path

import numpy as np

_SRC = Path(os.environ.get("BRINICLE_SRC", Path(__file__).resolve().parents[2] / "brinicle"))


def _load_upstream_client():
	"""brinicle's Client: from the checkout at BRINICLE_SRC if present, else the pip package."""
	path = _SRC / "brinicle" / "client.py"
	if path.is_file():
		spec = importlib.util.spec_from_file_location("brinicle_upstream_client", path)
		mod = importlib.util.module_from_spec(spec)
		spec.loader.exec_module(mod)
		return mod
	import brinicle.client as mod  # pip install brinicle
	return mod


class BrinicleClient:
	def __init__(self, base_url: str = "http://localhost:1984"):
		self._mod = _load_upstream_client()
		self.c = self._mod.Client(base_url)

	def create_index(self, index_name, dim, M=16, ef_construction=200, ef_search=64,
	                 seed=0, build_n_threads=2, delta_ratio=0.10):
		try:
			self.c.drop_index(index_name)
		except self._mod.BrinicleError as e:
			if e.status != 404:
				raise
		return self.c.create_index(
			index_name, dim=dim, M=M, ef_construction=ef_construction, ef_search=ef_search,
			seed=seed, build_n_threads=build_n_threads, delta_ratio=delta_ratio,
		)

	def build(self, index_name, ids, X):
		"""Whole build in one streamed request; returns when the build job is done."""
		return self.c.ingest(index_name, ids, X, mode="build", optimize=False, wait=True)

	def delete_items(self, index_name, external_ids):
		return self.c.delete_items(index_name, external_ids)

	def load_index(self, index_name):
		# The server opens every index in its data dir at startup.
		return self.c.info(index_name)

	def search(self, index_name, query, k=10, efs=64):
		return self.c.search(index_name, query, k=k, efs=efs)

	def search_batch(self, index_name, queries, k=10, efs=64, n_jobs=1):
		return self.c.search_batch(index_name, np.asarray(queries, dtype=np.float32), k=k, efs=efs, n_jobs=n_jobs)

	def close(self):
		self.c.close()

	def __enter__(self):
		return self

	def __exit__(self, *exc):
		self.close()

