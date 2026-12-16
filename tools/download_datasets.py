#!/usr/bin/env python3
"""
Download & unpack real public ANN-Benchmarks datasets (.hdf5 -> .fvecs/.ivecs)
for independent local verification of 0xNB-SubBitQ vs RaBitQ (SIGMOD '24).

Usage:
    python3 tools/download_datasets.py /tmp/ann_datasets [fmnist|sift|glove|all]
"""
import os
import sys
import urllib.request

try:
    import h5py
    import numpy as np
except ImportError:
    print("Install helper deps once: pip install h5py numpy")
    sys.exit(1)

DATASETS = {
    "fmnist": ("fmnist784", "http://ann-benchmarks.com/fashion-mnist-784-euclidean.hdf5"),
    "sift": ("sift1m", "http://ann-benchmarks.com/sift-128-euclidean.hdf5"),
    "glove": ("glove100", "http://ann-benchmarks.com/glove-100-angular.hdf5"),
}


def write_fvecs(path, arr):
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    n, d = arr.shape
    dim_col = np.full((n, 1), d, dtype=np.int32).view(np.float32)
    np.hstack([dim_col, arr]).tofile(path)


def write_ivecs(path, arr):
    arr = np.ascontiguousarray(arr, dtype=np.int32)
    n, k = arr.shape
    dim_col = np.full((n, 1), k, dtype=np.int32)
    np.hstack([dim_col, arr]).tofile(path)


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "/tmp/ann_datasets"
    which = sys.argv[2] if len(sys.argv) > 2 else "all"
    os.makedirs(out_dir, exist_ok=True)

    keys = list(DATASETS.keys()) if which == "all" else [which]
    for k in keys:
        if k not in DATASETS:
            print(f"Unknown dataset key: {k} (use fmnist, sift, glove, or all)")
            sys.exit(1)
        prefix, url = DATASETS[k]
        h5_path = os.path.join(out_dir, f"{prefix}.hdf5")
        base_out = os.path.join(out_dir, f"{prefix}_base.fvecs")
        if os.path.exists(base_out):
            print(f"[OK] {prefix} already unpacked in {out_dir}")
            continue
        if not os.path.exists(h5_path):
            print(f"[GET] Downloading {url} ...")
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req) as resp, open(h5_path, "wb") as out_f:
                while chunk := resp.read(1024 * 1024):
                    out_f.write(chunk)
        print(f"[UNPACK] Converting {h5_path} -> .fvecs/.ivecs ...")
        with h5py.File(h5_path, "r") as f:
            write_fvecs(os.path.join(out_dir, f"{prefix}_base.fvecs"), f["train"][:])
            write_fvecs(os.path.join(out_dir, f"{prefix}_query.fvecs"), f["test"][:])
            write_ivecs(os.path.join(out_dir, f"{prefix}_gt.ivecs"), f["neighbors"][:])
        print(f"[DONE] {prefix} ready.")


if __name__ == "__main__":
    main()
