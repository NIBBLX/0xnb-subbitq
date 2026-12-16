#!/usr/bin/env python3
"""End-to-end verification of 0xNB-SubBitQ v1.1.0 Python API."""

import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from oxnb_subbitq import SubBitQIndex


def main() -> None:
    rng = np.random.default_rng(1234)
    n, d = 1500, 128
    # Low-rank anisotropic embeddings (like real LLM / image embeddings)
    basis = rng.standard_normal((32, d)).astype(np.float32)
    X = (rng.standard_normal((n, 32)).astype(np.float32) @ basis) + 0.05 * rng.standard_normal((n, d)).astype(np.float32)
    Q = X[:20].copy() + 0.01 * rng.standard_normal((20, d)).astype(np.float32)

    for metric in ("l2", "cosine", "ip"):
        idx = SubBitQIndex(nlist=16, metric=metric, subspace_dim=64)
        idx.fit(X)
        assert idx.num_vectors == n
        assert idx.dim == d
        assert idx.metric == metric

        dists_1t, ids_1t = idx.search(Q, k=5, nprobe=16, num_threads=1, raw_data=X, rerank_k=40)
        dists_4t, ids_4t = idx.search(Q, k=5, nprobe=16, num_threads=4, raw_data=X, rerank_k=40)
        assert np.array_equal(ids_1t, ids_4t), f"MT mismatch on {metric}"
        assert np.allclose(dists_1t, dists_4t, atol=1e-5), f"MT dist mismatch on {metric}"

        if metric in ("l2", "cosine"):
            hits = sum(int(ids_1t[i, 0] == i) for i in range(20))
            assert hits >= 18, f"Expected >=18/20 top-1 self-hits on {metric}, got {hits}"

        # Filtered search: restrict strictly to even IDs in [0..100]
        allowed = [i for i in range(0, 100, 2)]
        f_dists, f_ids = idx.search_filtered(Q[0], allowed_ids=allowed, k=5, nprobe=16)
        assert all(int(vid) in allowed for vid in f_ids if vid >= 0), "Filter leaked disallowed ID!"

        # Dynamic insert + remove + compact + atomic save/load roundtrip
        idx.insert(Q[0], 999999)
        assert idx.num_vectors == n + 1
        idx.remove_ids([0, 1, 2])
        removed = idx.compact()
        assert removed == 3 and idx.num_vectors == n - 2

        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, f"test_{metric}.oxnb")
            idx.save(p)
            idx2 = SubBitQIndex.load(p)
            assert idx2.num_vectors == idx.num_vectors
            assert idx2.metric == metric
            d_before, i_before = idx.search(Q[:5], k=5, nprobe=16, num_threads=1)
            d_after, i_after = idx2.search(Q[:5], k=5, nprobe=16, num_threads=1)
            assert np.array_equal(i_before, i_after), "Save/load ID mismatch!"
            assert np.allclose(d_before, d_after, atol=1e-6), "Save/load dist mismatch!"

            # Tamper 1 bit -> CRC32 must reject
            raw = bytearray(Path(p).read_bytes())
            raw[-1] ^= 0x01
            Path(p).write_bytes(bytes(raw))
            try:
                SubBitQIndex.load(p)
                raise AssertionError("CRC32 failed to catch tampered file!")
            except IOError:
                pass

        print(f"[PASS] Python API verified for metric='{metric}' (RAM={idx.memory_bytes / 1024:.1f} KiB)")

    print("ALL 0xNB-SubBitQ v1.1.0 PYTHON API TESTS PASSED!")


if __name__ == "__main__":
    main()
