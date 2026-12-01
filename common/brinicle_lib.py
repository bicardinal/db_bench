"""Load a specific brinicle build (_brinicle*.so) so different builds can be compared.

    --brinicle-lib ./_brinicle.cpython-314-x86_64-linux-gnu.so            (old build)
    --brinicle-lib ../brinicle/brinicle/_brinicle.cpython-314-x86_64-linux-gnu.so   (new build)

Without --brinicle-lib, the normal `import _brinicle` resolution is used.
"""
import hashlib
import importlib.machinery
import importlib.util
from pathlib import Path


def load_vector_engine(lib_path=None):
	"""Return (VectorEngine class, info dict)."""
	if lib_path:
		path = str(Path(lib_path).resolve())
		loader = importlib.machinery.ExtensionFileLoader("_brinicle", path)
		spec = importlib.util.spec_from_file_location("_brinicle", path, loader=loader)
		mod = importlib.util.module_from_spec(spec)
		loader.exec_module(mod)
	else:
		import _brinicle as mod
		path = str(Path(mod.__file__).resolve())
	with open(path, "rb") as f:
		sha = hashlib.sha256(f.read()).hexdigest()[:12]
	return mod.VectorEngine, {"brinicle_lib": path, "brinicle_lib_sha256": sha}
