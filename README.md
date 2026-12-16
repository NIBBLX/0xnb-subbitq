<p align="center">
  <img src="assets/nibblx_banner.png" alt="NIBBLX — OWN EVERY BIT." height="76"/>
  &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
  <img src="assets/0xnb_logo.png?v=2" alt="0xNB — NIBBLX 4 BITS" height="72"/>
</p>

# 0xNB-SubBitQ

**Sub-1-Bit Vector Quantization & Zero-Rebuild Dynamic ANN Engine in Pure C++20**  
*Own Every Bit.* — Built by **0xNB (NIBBLX · 4 BITS)**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-orange.svg)](LICENSE)
[![Standard: C++20](https://img.shields.io/badge/C%2B%2B-20-blue.svg)](#)
[![Dependencies: Zero](https://img.shields.io/badge/Dependencies-Zero-brightgreen.svg)](#)
[![Sanitizers: ASan+UBSan](https://img.shields.io/badge/ASan%20%2B%20UBSan-9%2F9%20PASS-brightgreen.svg)](#)

<p align="center">
  <img src="assets/0xnb_subbitq_benchmark.png" alt="0xNB-SubBitQ vs RaBitQ Benchmark" width="100%"/>
</p>

> **Technical Whitepaper:** [Read 0xNB-SubBitQ v1.0.0 Branded Whitepaper (PDF)](docs/0xnb-subbitq-v1.0.0-whitepaper.pdf)

## Overview

`0xNB-SubBitQ` is a standalone, zero-dependency **Pure C++20** vector quantization engine designed to break past the 1-bit-per-dimension floor of **RaBitQ (ACM SIGMOD 2024)** on commodity CPUs (AVX2+FMA with portable scalar fallback).

### Four Core Engineering Improvements over SIGMOD '24 RaBitQ
1. **Spectrum-Adaptive PCA Subspace + Strictly Orthonormal Block-FHT**: Compresses high-dimensional residuals into an energy-gated subspace (`k <= D`, multiple of 32, zero power-of-2 padding bloat) while preserving the **exact full-$D$ residual norm** `||r||^2` in `f_add`.
2. **Compact BF16 SoA Metadata (`5 B/vec` vs `12 B/vec`)**: Packs `f_add` and `f_rescale` into IEEE-754 `bfloat16` (2 bytes each, full FP32 exponent range—zero overflow on SIFT) and `popcnt` into `uint8_t` (1 byte for `code_dim <= 255`), cutting hidden metadata overhead by **58%**.
3. **Linear-Operator Query Pre-Rotation**: Precomputes `P(U_k^T c)` per IVF centroid at build time so every query projects and rotates **once per query** instead of `nprobe` times.
4. **Zero-Rebuild Dynamic Index (`insert()`, `erase()`, `compact()`)**: Supports live O(1)-amortized vector insertion, arbitrary `uint32_t` ID O(1) tombstoning, and localized list compaction without rebuilding centroids or PCA.

## Dual-Hardware Equal-Recall@10 Benchmarks (1-Thread CPU)

Both **RaBitQ (SIGMOD '24)** and **`0xNB-SubBitQ`** share the **exact same IVF k-means++ centroids, Block-FHT rotation, 32-vector AVX2 `vpshufb` FastScan kernel, and 8-wide AVX2 movemask distance pruning**—zero baseline handicapping. All RAM figures include **100% of codes, metadata, and PCA basis**.

### 1. Consumer Laptop — AMD Ryzen 3 7320U (8 GB RAM, WSL Ubuntu, 1-Thread)

| Real Dataset | Engine & Config | Total RAM (MiB) | Recall@10 | QPS | Result |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **SIFT-1M** (1M × 128-D) | RaBitQ (SIGMOD '24, `RR=100`) | 26.83 | 94.16% | 2,585.1 | Baseline |
| **SIFT-1M** (`sub=96`) | **0xNB-SubBitQ** (`RR=140`) | **16.45 (1.63x less)** | **94.27%** | **3,422.3 (1.32x)** | **Strict 3-Axis Win** |
| **SIFT-1M** (`sub=96`) | **0xNB-SubBitQ** (`RR=170`) | **16.45 (1.63x less)** | **95.44%** | **3,193.1 (1.24x)** | **Strict 3-Axis Win** |
| **SIFT-1M** (`sub=96`) | **0xNB-SubBitQ** (`RR=200`) | **16.45 (1.63x less)** | **96.32%** | **3,109.7 (1.20x)** | **Strict 3-Axis Win** |
| **Fashion-MNIST-784** (60K × 784-D) | RaBitQ (SIGMOD '24, `RR=100`) | 6.60 | 99.93% | 3,058.3 | Baseline |
| **Fashion-MNIST-784** (`sub=128`) | **0xNB-SubBitQ** (`RR=100`) | **1.65 (4.01x less)** | 99.40% | **5,732.3 (1.87x)** | **4x Less RAM, 1.87x QPS** |
| **Fashion-MNIST-784** (`sub=128`) | **0xNB-SubBitQ** (`RR=200`) | **1.65 (4.01x less)** | **99.79%** | **3,458.3 (1.13x)** | **4x Less RAM, 1.13x QPS** |

### 2. Server CPU — Intel Xeon Platinum 8481C (1-Thread)

| Real Dataset | Engine & Config | Total RAM (MiB) | Recall@10 | QPS | Result |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **SIFT-1M** (1M × 128-D) | RaBitQ (SIGMOD '24, `RR=100`) | 26.83 | 94.16% | 4,534.8 | Baseline |
| **SIFT-1M** (`sub=96`) | **0xNB-SubBitQ** (`RR=140`) | **16.45 (1.63x less)** | **94.27%** | **4,790.7 (1.06x)** | **Strict 3-Axis Win** |
| **SIFT-1M** (Full-D BF16) | **0xNB-SubBitQ** (`sub=128, RR=100`) | **20.34 (1.32x less)** | **94.23%** | **5,286.6 (1.13x)** | **Strict 3-Axis Win** |
| **Fashion-MNIST-784** (60K × 784-D) | RaBitQ (SIGMOD '24, `RR=100`) | 6.60 | 99.93% | 3,422.7 | Baseline |
| **Fashion-MNIST-784** (`sub=128`) | **0xNB-SubBitQ** (`RR=150`) | **1.65 (4.01x less)** | **99.72%** | **6,391.5 (1.87x)** | **4x Less RAM, 1.87x QPS** |
| **GloVe-100** (1.18M × 100-D, Angular) | RaBitQ (SIGMOD '24, `RR=100`) | 31.72 | 77.18% | 4,563.2 | Baseline |
| **GloVe-100** (`sub=96`) | **0xNB-SubBitQ** (`RR=200`) | **19.41 (1.63x less)** | **78.31%** | **4,555.7 (1.00x)** | **39% Less RAM, +1.13% R@10** |

## Independent Verification

```bash
make asan && make scalar && make test && make all
python3 tools/download_datasets.py /tmp/ann_datasets fmnist
python3 tools/download_datasets.py /tmp/ann_datasets sift
./build/bench_pareto /tmp/ann_datasets
```

## Author & License
- **Author**: Akash Patra — **0xNB (NIBBLX · 4 BITS)** (`ORCID: 0009-0002-6774-7734`)
- **License**: Apache License 2.0
