<p align="center">
  <img src="assets/0xnb_logo.png?v=2" alt="0xNB — NIBBLX 4 BITS" width="360"/>
</p>

# 0xNB-SubBitQ

**Sub-1-Bit Vector Quantization & Zero-Rebuild Dynamic ANN Engine in Pure C++20**  
*Own Every Bit.* — Built by **0xNB (NIBBLX · 4 BITS)**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-orange.svg)](LICENSE)
[![Standard: C++20](https://img.shields.io/badge/C%2B%2B-20-blue.svg)](#)
[![Dependencies: Zero](https://img.shields.io/badge/Dependencies-Zero-brightgreen.svg)](#)
[![Sanitizers: ASan+UBSan](https://img.shields.io/badge/ASan%20%2B%20UBSan-9%2F9%20PASS-brightgreen.svg)](#)

---

## Overview

`0xNB-SubBitQ` is a standalone, zero-dependency **Pure C++20** vector quantization engine designed to push past the 1-bit-per-dimension floor of **RaBitQ (ACM SIGMOD 2024)** on commodity CPUs (AVX2+FMA with portable scalar fallback).

### Four Core Engineering Improvements over SIGMOD '24 RaBitQ
1. **Spectrum-Adaptive PCA Subspace + Strictly Orthonormal Block-FHT**: Compresses high-dimensional residuals into an energy-gated subspace (`k <= D`, multiple of 32, zero power-of-2 padding bloat) while preserving the **exact full-$D$ residual norm** $\|r\|^2$ in `f_add`.
2. **Compact BF16 SoA Metadata (`5 B/vec` vs `12 B/vec`)**: Packs `f_add` and `f_rescale` into IEEE-754 `bfloat16` (2 bytes each, full FP32 exponent range—zero overflow on SIFT) and `popcnt` into `uint8_t` (1 byte for `code_dim <= 255`), cutting hidden metadata overhead by **58%**.
3. **Linear-Operator Query Pre-Rotation**: Precomputes $P(U_k^T c)$ per IVF centroid at build time so every query projects and rotates **once per query** instead of `nprobe` times.
4. **Zero-Rebuild Dynamic Index (`insert()`, `erase()`, `compact()`)**: Supports live $O(1)$-amortized vector insertion, arbitrary `uint32_t` ID $O(1)$ tombstoning, and localized list compaction without rebuilding centroids or PCA.

---

## Equal-Recall@10 Real-Dataset Benchmarks (1-Thread CPU)

Both **RaBitQ (SIGMOD '24)** and **`0xNB-SubBitQ`** are given the **exact same shared IVF k-means++ centroids, Block-FHT rotation, 32-vector AVX2 `vpshufb` FastScan kernel, and 8-wide AVX2 movemask distance pruning**—zero baseline handicapping. All RAM figures include **100% of codes, metadata, and PCA basis**.

*(Measured on Intel Xeon Platinum 8481C, 1 thread, `-O3 -march=native`; reproduce locally on any x86-64/WSL CPU with the commands below.)*

| Real ANN-Benchmarks Dataset | Engine & Config | Total RAM (MiB) | True b/dim | Recall@10 | QPS | Outcome |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **SIFT-1M** (1M × 128-D) | RaBitQ (SIGMOD '24, `RR=100`) | 26.83 | 1.758 | 94.16% | 4,807.2 | Baseline |
| **SIFT-1M** (`sub=96`) | **0xNB-SubBitQ** (`RR=140`) | **16.45 (1.63x less)** | **1.078** | **94.27%** | **5,025.9 (1.05x)** | **Strict 3-Axis Win** |
| **SIFT-1M** (Full-D BF16) | **0xNB-SubBitQ** (`sub=128, RR=100`) | **20.34 (1.32x less)** | **1.333** | **94.23%** | **5,130.5 (1.08x)** | **Strict 3-Axis Win** |
| **Fashion-MNIST-784** (60K × 784-D) | RaBitQ (SIGMOD '24, `RR=100`) | 6.60 | 1.177 | 99.93% | 3,436.9 | Baseline |
| **Fashion-MNIST-784** (`sub=128`) | **0xNB-SubBitQ** (`RR=150`) | **1.65 (4.01x less)** | **0.294** | **99.72%** | **6,404.0 (1.86x)** | **4x Less RAM, 1.86x QPS** |
| **Fashion-MNIST-784** (`sub=128`) | **0xNB-SubBitQ** (`RR=200`) | **1.65 (4.01x less)** | **0.294** | **99.79%** | **5,366.6 (1.56x)** | **4x Less RAM, 1.56x QPS** |
| **GloVe-100** (1.18M × 100-D, Angular) | RaBitQ (SIGMOD '24, `RR=100`) | 31.72 | 2.249 | 77.18% | 3,919.6 | Baseline |
| **GloVe-100** (`sub=96`) | **0xNB-SubBitQ** (`RR=200`) | **19.41 (1.63x less)** | **1.376** | **78.31%** | 3,686.0 (0.94x) | **39% Less RAM, +1.13% R@10** |

---

## Independent Verification (Run on Your Own Machine)

### 1. Run All 9/9 Unit, Security, ASan+UBSan & Scalar Parity Gates
```bash
make asan
make scalar
make test
make all
```

### 2. Download Real Public Datasets & Run Equal-Recall Pareto Benchmark
```bash
python3 tools/download_datasets.py /tmp/ann_datasets fmnist
python3 tools/download_datasets.py /tmp/ann_datasets sift
./build/bench_pareto /tmp/ann_datasets
```

---

## Author & License
- **Author**: Akash Patra — **0xNB (NIBBLX · 4 BITS)** (`ORCID: 0009-0002-6774-7734`)
- **License**: Apache License 2.0
