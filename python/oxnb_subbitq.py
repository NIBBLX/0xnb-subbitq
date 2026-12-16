"""
0xNB-SubBitQ v1.1.0 — Zero-Copy Python API (Faiss-like drop-in wrapper)
Brand: 0xNB (NIBBLX · 4 BITS) | "Own Every Bit."

Requires only Python stdlib (ctypes) + numpy, backed by `build/liboxnb_subbitq.so`.
Build the shared library once with: `make python`
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Iterable, Optional, Tuple

import numpy as np

_METRIC_MAP = {
    "l2": 0,
    "euclidean": 0,
    "cosine": 1,
    "cos": 1,
    "ip": 2,
    "inner_product": 2,
    "dot": 2,
    "mips": 2,
}

_METRIC_REV = {0: "l2", 1: "cosine", 2: "ip"}


def _load_library(lib_path: Optional[str] = None) -> ctypes.CDLL:
    candidates = []
    if lib_path:
        candidates.append(Path(lib_path))
    env_path = os.environ.get("OXNB_SUBBITQ_LIB")
    if env_path:
        candidates.append(Path(env_path))
    repo_root = Path(__file__).resolve().parent.parent
    candidates.extend([
        repo_root / "build" / "liboxnb_subbitq.so",
        repo_root / "build" / "liboxnb_subbitq.dylib",
        Path("liboxnb_subbitq.so"),
    ])

    for path in candidates:
        if path.exists():
            lib = ctypes.CDLL(str(path))
            _configure_signatures(lib)
            return lib

    raise FileNotFoundError(
        "Could not find liboxnb_subbitq.so. Build it first with: `make python`"
    )


def _configure_signatures(lib: ctypes.CDLL) -> None:
    c_void_p = ctypes.c_void_p
    c_float_p = ctypes.POINTER(ctypes.c_float)
    c_u32_p = ctypes.POINTER(ctypes.c_uint32)
    c_i64_p = ctypes.POINTER(ctypes.c_int64)

    lib.oxnb_create.restype = c_void_p
    lib.oxnb_destroy.argtypes = [c_void_p]
    lib.oxnb_last_error.argtypes = [c_void_p]
    lib.oxnb_last_error.restype = ctypes.c_char_p

    lib.oxnb_build_auto.argtypes = [
        c_void_p, c_float_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
        ctypes.c_uint8, ctypes.c_size_t, ctypes.c_float, ctypes.c_size_t,
        ctypes.c_size_t, ctypes.c_uint64,
    ]
    lib.oxnb_build_auto.restype = ctypes.c_int

    lib.oxnb_insert.argtypes = [c_void_p, c_float_p, ctypes.c_uint32]
    lib.oxnb_insert.restype = ctypes.c_int

    lib.oxnb_erase.argtypes = [c_void_p, ctypes.c_uint32]
    lib.oxnb_erase.restype = ctypes.c_int

    lib.oxnb_compact.argtypes = [c_void_p]
    lib.oxnb_compact.restype = ctypes.c_size_t

    lib.oxnb_search_batch.argtypes = [
        c_void_p, c_float_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
        ctypes.c_size_t, c_float_p, ctypes.c_size_t, c_i64_p, c_float_p,
    ]
    lib.oxnb_search_batch.restype = ctypes.c_int

    lib.oxnb_search_filtered.argtypes = [
        c_void_p, c_float_p, ctypes.c_size_t, ctypes.c_size_t,
        c_u32_p, ctypes.c_size_t, c_float_p, ctypes.c_size_t, c_i64_p, c_float_p,
    ]
    lib.oxnb_search_filtered.restype = ctypes.c_int

    lib.oxnb_save.argtypes = [c_void_p, ctypes.c_char_p]
    lib.oxnb_save.restype = ctypes.c_int

    lib.oxnb_load.argtypes = [c_void_p, ctypes.c_char_p]
    lib.oxnb_load.restype = ctypes.c_int

    for fn in (
        "oxnb_num_vectors", "oxnb_dim", "oxnb_code_dim",
        "oxnb_subspace_dim", "oxnb_memory_bytes",
    ):
        f = getattr(lib, fn)
        f.argtypes = [c_void_p]
        f.restype = ctypes.c_size_t

    lib.oxnb_metric.argtypes = [c_void_p]
    lib.oxnb_metric.restype = ctypes.c_uint8


class SubBitQIndex:
    """Faiss-style drop-in Python wrapper around Pure C++20 0xNB-SubBitQ v1.1.0."""

    def __init__(
        self,
        nlist: int = 64,
        metric: str = "l2",
        subspace_dim: int = 0,
        energy_threshold: float = 0.93,
        pca_samples: int = 12000,
        kmeans_iters: int = 10,
        seed: int = 42,
        lib_path: Optional[str] = None,
    ) -> None:
        key = metric.lower().strip()
        if key not in _METRIC_MAP:
            raise ValueError(f"Unsupported metric '{metric}'. Use 'l2', 'cosine', or 'ip'.")
        self._lib = _load_library(lib_path)
        self._handle = self._lib.oxnb_create()
        if not self._handle:
            raise MemoryError("Failed to allocate SubBitQIndex handle")
        self._nlist = int(nlist)
        self._metric_code = _METRIC_MAP[key]
        self._subspace_dim = int(subspace_dim)
        self._energy_threshold = float(energy_threshold)
        self._pca_samples = int(pca_samples)
        self._kmeans_iters = int(kmeans_iters)
        self._seed = int(seed)

    def __del__(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.oxnb_destroy(self._handle)
            self._handle = None

    def _err(self) -> str:
        raw = self._lib.oxnb_last_error(self._handle)
        return raw.decode("utf-8", errors="replace") if raw else "unknown error"

    def fit(self, vectors: np.ndarray) -> "SubBitQIndex":
        """Train IVF centroids + PCA subspace and index all vectors in one call."""
        arr = np.ascontiguousarray(vectors, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError("vectors must be a 2D array of shape (N, D)")
        n, d = arr.shape
        rc = self._lib.oxnb_build_auto(
            self._handle,
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            n,
            d,
            self._nlist,
            self._metric_code,
            self._subspace_dim,
            self._energy_threshold,
            self._pca_samples,
            self._kmeans_iters,
            self._seed,
        )
        if rc != 0:
            raise RuntimeError(f"build_auto failed: {self._err()}")
        return self

    def insert(self, vec: np.ndarray, vec_id: int) -> None:
        """Zero-rebuild live insertion of a single vector with arbitrary uint32 ID."""
        arr = np.ascontiguousarray(vec, dtype=np.float32)
        if arr.ndim != 1 or arr.shape[0] != self.dim:
            raise ValueError(f"Expected 1D vector of length {self.dim}")
        rc = self._lib.oxnb_insert(
            self._handle,
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(vec_id),
        )
        if rc != 0:
            raise RuntimeError(f"insert failed: {self._err()}")

    def add(self, vectors: np.ndarray, ids: Optional[Iterable[int]] = None) -> None:
        """Faiss-style add: builds if empty, or dynamically inserts if already built."""
        arr = np.ascontiguousarray(vectors, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        if self.num_vectors == 0 and ids is None:
            self.fit(arr)
            return
        start_id = self.num_vectors
        id_list = list(ids) if ids is not None else list(range(start_id, start_id + arr.shape[0]))
        if len(id_list) != arr.shape[0]:
            raise ValueError("ids length must match number of vectors")
        for row, vid in zip(arr, id_list):
            self.insert(row, int(vid))

    def remove_ids(self, ids: Iterable[int]) -> int:
        """O(1) tombstone deletion for one or more vector IDs."""
        removed = 0
        for vid in ids:
            if self._lib.oxnb_erase(self._handle, int(vid)) == 1:
                removed += 1
        return removed

    def compact(self) -> int:
        """Localized compaction reclaiming tombstoned vectors without global rebuild."""
        return int(self._lib.oxnb_compact(self._handle))

    def search(
        self,
        queries: np.ndarray,
        k: int = 10,
        nprobe: int = 16,
        num_threads: int = 0,
        raw_data: Optional[np.ndarray] = None,
        rerank_k: int = 0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Multi-threaded batch search returning (distances, ids) shaped (NQ, k)."""
        q = np.ascontiguousarray(queries, dtype=np.float32)
        single = (q.ndim == 1)
        if single:
            q = q[None, :]
        if q.ndim != 2 or q.shape[1] != self.dim:
            raise ValueError(f"queries must have shape (NQ, {self.dim})")

        nq = q.shape[0]
        out_ids = np.empty((nq, k), dtype=np.int64)
        out_dists = np.empty((nq, k), dtype=np.float32)

        raw_ptr = ctypes.POINTER(ctypes.c_float)()
        raw_arr = None
        if raw_data is not None and rerank_k > 0:
            raw_arr = np.ascontiguousarray(raw_data, dtype=np.float32)
            raw_ptr = raw_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

        rc = self._lib.oxnb_search_batch(
            self._handle,
            q.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            nq,
            int(k),
            int(nprobe),
            int(num_threads),
            raw_ptr,
            int(rerank_k),
            out_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            out_dists.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if rc != 0:
            raise RuntimeError("search_batch failed")
        if single:
            return out_dists[0], out_ids[0]
        return out_dists, out_ids

    def search_filtered(
        self,
        query: np.ndarray,
        allowed_ids: Iterable[int],
        k: int = 10,
        nprobe: int = 16,
        raw_data: Optional[np.ndarray] = None,
        rerank_k: int = 0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Metadata-filtered search restricting results strictly to allowed_ids."""
        q = np.ascontiguousarray(query, dtype=np.float32)
        if q.ndim != 1 or q.shape[0] != self.dim:
            raise ValueError(f"query must be 1D of length {self.dim}")
        allowed = np.ascontiguousarray(np.fromiter(allowed_ids, dtype=np.uint32))

        out_ids = np.empty(k, dtype=np.int64)
        out_dists = np.empty(k, dtype=np.float32)

        raw_ptr = ctypes.POINTER(ctypes.c_float)()
        raw_arr = None
        if raw_data is not None and rerank_k > 0:
            raw_arr = np.ascontiguousarray(raw_data, dtype=np.float32)
            raw_ptr = raw_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

        rc = self._lib.oxnb_search_filtered(
            self._handle,
            q.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(k),
            int(nprobe),
            allowed.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            allowed.shape[0],
            raw_ptr,
            int(rerank_k),
            out_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            out_dists.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if rc != 0:
            raise RuntimeError("search_filtered failed")
        return out_dists, out_ids

    def save(self, path: str) -> None:
        """Crash-safe atomic save with IEEE CRC32 checksum."""
        rc = self._lib.oxnb_save(self._handle, str(path).encode("utf-8"))
        if rc != 0:
            raise IOError(f"Failed to save index to {path}")

    @classmethod
    def load(cls, path: str, lib_path: Optional[str] = None) -> "SubBitQIndex":
        """Load and CRC32-verify an index file saved with save()."""
        obj = cls(lib_path=lib_path)
        rc = obj._lib.oxnb_load(obj._handle, str(path).encode("utf-8"))
        if rc != 0:
            raise IOError(f"Failed to load index from {path}: {obj._err()}")
        obj._metric_code = int(obj._lib.oxnb_metric(obj._handle))
        return obj

    @property
    def num_vectors(self) -> int:
        return int(self._lib.oxnb_num_vectors(self._handle))

    @property
    def dim(self) -> int:
        return int(self._lib.oxnb_dim(self._handle))

    @property
    def code_dim(self) -> int:
        return int(self._lib.oxnb_code_dim(self._handle))

    @property
    def subspace_dim(self) -> int:
        return int(self._lib.oxnb_subspace_dim(self._handle))

    @property
    def memory_bytes(self) -> int:
        return int(self._lib.oxnb_memory_bytes(self._handle))

    @property
    def metric(self) -> str:
        return _METRIC_REV.get(int(self._lib.oxnb_metric(self._handle)), "l2")
