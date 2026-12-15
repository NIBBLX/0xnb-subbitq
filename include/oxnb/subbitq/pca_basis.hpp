#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <vector>

#include "oxnb/subbitq/simd_kernels.hpp"

namespace oxnb::subbitq {

// ============================================================================
// Zero-Dependency Pure C++20 PCA / Energy-Spectrum Subspace Trainer
// - For D <= 256: exact cyclic Jacobi eigendecomposition of D x D covariance.
// - For D > 256: Randomized Block-Subspace Iteration + Rayleigh-Ritz (exact
//   top-k eigenvectors + exact total trace for cumulative energy ratio).
// ============================================================================
struct PCABasis {
    size_t input_dim = 0;
    size_t target_dim = 0;          // k <= input_dim
    float energy_captured = 1.0f;   // sum_{i<k} lambda_i / trace(C)
    std::vector<float> components;  // k x input_dim (row-major orthonormal rows)
    std::vector<float> eigenvalues; // top-k eigenvalues

    // Exact cyclic Jacobi eigendecomposition of symmetric n x n matrix A (row-major).
    // Returns sorted descending eigenvalues and row-major eigenvectors (each row is an eigenvector).
    static void jacobi_eigen_symmetric(
        std::vector<double>& A,
        size_t n,
        std::vector<double>& evals,
        std::vector<double>& evecs_row_major,
        size_t max_sweeps = 20
    ) {
        std::vector<double> V(n * n, 0.0);
        for (size_t i = 0; i < n; ++i) V[i * n + i] = 1.0;

        for (size_t sweep = 0; sweep < max_sweeps; ++sweep) {
            double off_norm = 0.0;
            for (size_t p = 0; p < n; ++p) {
                for (size_t q = p + 1; q < n; ++q) {
                    off_norm += A[p * n + q] * A[p * n + q];
                }
            }
            if (off_norm < 1e-18) break;

            for (size_t p = 0; p < n; ++p) {
                for (size_t q = p + 1; q < n; ++q) {
                    double apq = A[p * n + q];
                    if (std::abs(apq) < 1e-14) continue;
                    double app = A[p * n + p];
                    double aqq = A[q * n + q];
                    double tau = (aqq - app) / (2.0 * apq);
                    double t = (tau >= 0.0)
                                   ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                   : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                    double c = 1.0 / std::sqrt(1.0 + t * t);
                    double s = t * c;

                    A[p * n + p] = app - t * apq;
                    A[q * n + q] = aqq + t * apq;
                    A[p * n + q] = 0.0;
                    A[q * n + p] = 0.0;

                    for (size_t r = 0; r < n; ++r) {
                        if (r == p || r == q) continue;
                        double arp = A[r * n + p];
                        double arq = A[r * n + q];
                        double nrp = c * arp - s * arq;
                        double nrq = s * arp + c * arq;
                        A[r * n + p] = nrp;
                        A[p * n + r] = nrp;
                        A[r * n + q] = nrq;
                        A[q * n + r] = nrq;
                    }
                    for (size_t r = 0; r < n; ++r) {
                        double vrp = V[r * n + p];
                        double vrq = V[r * n + q];
                        V[r * n + p] = c * vrp - s * vrq;
                        V[r * n + q] = s * vrp + c * vrq;
                    }
                }
            }
        }

        std::vector<size_t> order(n);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](size_t i, size_t j) {
            return A[i * n + i] > A[j * n + j];
        });

        evals.resize(n);
        evecs_row_major.resize(n * n);
        for (size_t idx = 0; idx < n; ++idx) {
            size_t col = order[idx];
            evals[idx] = std::max(0.0, A[col * n + col]);
            for (size_t r = 0; r < n; ++r) {
                evecs_row_major[idx * n + r] = V[r * n + col];
            }
        }
    }

    // Orthonormalizes `k` rows of length `d` in-place via Modified Gram-Schmidt (2 passes).
    static void orthonormalize_rows(std::vector<double>& Q, size_t k, size_t d) {
        for (size_t i = 0; i < k; ++i) {
            double* qi = Q.data() + i * d;
            for (int pass = 0; pass < 2; ++pass) {
                for (size_t j = 0; j < i; ++j) {
                    const double* qj = Q.data() + j * d;
                    double dot = 0.0;
                    for (size_t c = 0; c < d; ++c) dot += qi[c] * qj[c];
                    for (size_t c = 0; c < d; ++c) qi[c] -= dot * qj[c];
                }
            }
            double norm = 0.0;
            for (size_t c = 0; c < d; ++c) norm += qi[c] * qi[c];
            norm = std::sqrt(norm);
            if (norm > 1e-12) {
                double inv = 1.0 / norm;
                for (size_t c = 0; c < d; ++c) qi[c] *= inv;
            }
        }
    }

    // Trains PCA on `n` centered residual vectors of dimension `d`.
    // If `requested_k == 0`, automatically selects `k` (multiple of 32, <= d)
    // capturing at least `energy_threshold` (e.g. 0.93f) of total variance.
    void fit(
        const float* residuals,
        size_t n,
        size_t d,
        size_t requested_k,
        float energy_threshold = 0.93f,
        size_t max_samples = 12000
    ) {
        input_dim = d;
        const size_t m = std::min(n, max_samples);
        const size_t stride = std::max<size_t>(1, n / m);
        std::vector<size_t> sample_idx;
        sample_idx.reserve(m);
        for (size_t i = 0; i < n && sample_idx.size() < m; i += stride) {
            sample_idx.push_back(i);
        }
        const size_t ns = sample_idx.size();

        // Compute mean & total covariance trace
        std::vector<double> mean(d, 0.0);
        for (size_t idx : sample_idx) {
            const float* v = residuals + idx * d;
            for (size_t j = 0; j < d; ++j) mean[j] += static_cast<double>(v[j]);
        }
        for (size_t j = 0; j < d; ++j) mean[j] /= static_cast<double>(ns);

        // Centered sample matrix X (ns x d)
        std::vector<float> X(ns * d);
        double total_trace = 0.0;
        for (size_t i = 0; i < ns; ++i) {
            const float* src = residuals + sample_idx[i] * d;
            float* dst = X.data() + i * d;
            for (size_t j = 0; j < d; ++j) {
                float val = static_cast<float>(static_cast<double>(src[j]) - mean[j]);
                dst[j] = val;
                total_trace += static_cast<double>(val) * static_cast<double>(val);
            }
        }
        total_trace /= static_cast<double>(std::max<size_t>(1, ns));
        if (total_trace < 1e-12) total_trace = 1.0;

        if (d <= 256) {
            // Exact covariance C = (X^T X) / ns
            std::vector<double> C(d * d, 0.0);
            for (size_t i = 0; i < ns; ++i) {
                const float* row = X.data() + i * d;
                for (size_t r = 0; r < d; ++r) {
                    double vr = static_cast<double>(row[r]);
                    double* cr = C.data() + r * d;
                    for (size_t c = r; c < d; ++c) {
                        cr[c] += vr * static_cast<double>(row[c]);
                    }
                }
            }
            const double inv_ns = 1.0 / static_cast<double>(ns);
            for (size_t r = 0; r < d; ++r) {
                for (size_t c = r; c < d; ++c) {
                    double val = C[r * d + c] * inv_ns;
                    C[r * d + c] = val;
                    C[c * d + r] = val;
                }
            }

            std::vector<double> evals, evecs;
            jacobi_eigen_symmetric(C, d, evals, evecs, 18);

            size_t k = requested_k;
            if (k == 0) {
                double cum = 0.0;
                size_t raw_k = d;
                for (size_t i = 0; i < d; ++i) {
                    cum += evals[i];
                    if (cum / total_trace >= static_cast<double>(energy_threshold)) {
                        raw_k = i + 1;
                        break;
                    }
                }
                k = std::min(d, align_up(std::max<size_t>(32, raw_k), 32));
            } else {
                k = std::min(d, k);
            }

            target_dim = k;
            components.resize(k * d);
            eigenvalues.resize(k);
            double captured = 0.0;
            for (size_t i = 0; i < k; ++i) {
                eigenvalues[i] = static_cast<float>(evals[i]);
                captured += evals[i];
                for (size_t j = 0; j < d; ++j) {
                    components[i * d + j] = static_cast<float>(evecs[i * d + j]);
                }
            }
            energy_captured = static_cast<float>(std::min(1.0, captured / total_trace));
        } else {
            // High-dimensional fast Randomized Block Subspace Iteration (d > 256, e.g., 784)
            const size_t k = std::min(d, (requested_k == 0) ? align_up(d / 4, 32) : requested_k);
            const size_t p = std::min(d, k + 16);  // oversampling

            // Random Gaussian/Rademacher initial basis Q (p x d)
            std::vector<double> Q(p * d);
            uint64_t rng = 0x9E3779B97F4A7C15ULL;
            auto next_rand = [&]() -> double {
                rng ^= rng >> 12;
                rng ^= rng << 25;
                rng ^= rng >> 27;
                uint64_t r = rng * 0x2545F4914F6CDD1DULL;
                return (static_cast<double>(r >> 11) * (1.0 / 9007199254740992.0)) * 2.0 - 1.0;
            };
            for (size_t i = 0; i < p * d; ++i) Q[i] = next_rand();
            orthonormalize_rows(Q, p, d);

            // 3 power iterations: Y = X * Q^T (ns x p), Q_new = Y^T * X (p x d)
            std::vector<float> Qf(p * d);
            std::vector<float> Y(ns * p);
            for (int iter = 0; iter < 3; ++iter) {
                for (size_t i = 0; i < p * d; ++i) Qf[i] = static_cast<float>(Q[i]);
                // Y[i, j] = dot(X[i], Qf[j])
                for (size_t i = 0; i < ns; ++i) {
                    const float* xi = X.data() + i * d;
                    float* yi = Y.data() + i * p;
                    for (size_t j = 0; j < p; ++j) {
                        yi[j] = dot_product(xi, Qf.data() + j * d, d);
                    }
                }
                std::fill(Q.begin(), Q.end(), 0.0);
                for (size_t i = 0; i < ns; ++i) {
                    const float* xi = X.data() + i * d;
                    const float* yi = Y.data() + i * p;
                    for (size_t j = 0; j < p; ++j) {
                        double yij = static_cast<double>(yi[j]);
                        double* qj = Q.data() + j * d;
                        for (size_t c = 0; c < d; ++c) {
                            qj[c] += yij * static_cast<double>(xi[c]);
                        }
                    }
                }
                orthonormalize_rows(Q, p, d);
            }

            // Rayleigh-Ritz on small p x p projected covariance: B = (Y^T Y) / ns
            for (size_t i = 0; i < p * d; ++i) Qf[i] = static_cast<float>(Q[i]);
            for (size_t i = 0; i < ns; ++i) {
                const float* xi = X.data() + i * d;
                float* yi = Y.data() + i * p;
                for (size_t j = 0; j < p; ++j) {
                    yi[j] = dot_product(xi, Qf.data() + j * d, d);
                }
            }
            std::vector<double> B(p * p, 0.0);
            for (size_t i = 0; i < ns; ++i) {
                const float* yi = Y.data() + i * p;
                for (size_t r = 0; r < p; ++r) {
                    double vr = static_cast<double>(yi[r]);
                    for (size_t c = r; c < p; ++c) {
                        B[r * p + c] += vr * static_cast<double>(yi[c]);
                    }
                }
            }
            const double inv_ns = 1.0 / static_cast<double>(ns);
            for (size_t r = 0; r < p; ++r) {
                for (size_t c = r; c < p; ++c) {
                    double val = B[r * p + c] * inv_ns;
                    B[r * p + c] = val;
                    B[c * p + r] = val;
                }
            }
            std::vector<double> evals, evecs_small;
            jacobi_eigen_symmetric(B, p, evals, evecs_small, 16);

            // Lift top-k eigenvectors: U_k = evecs_small[0..k) * Q
            target_dim = k;
            components.assign(k * d, 0.0f);
            eigenvalues.resize(k);
            double captured = 0.0;
            for (size_t i = 0; i < k; ++i) {
                eigenvalues[i] = static_cast<float>(evals[i]);
                captured += evals[i];
                for (size_t r = 0; r < p; ++r) {
                    double w = evecs_small[i * p + r];
                    const double* qr = Q.data() + r * d;
                    float* dst = components.data() + i * d;
                    for (size_t c = 0; c < d; ++c) {
                        dst[c] += static_cast<float>(w * qr[c]);
                    }
                }
            }
            energy_captured = static_cast<float>(std::min(1.0, captured / total_trace));
        }
    }

    // Projects `in` (length `input_dim`) -> `out` (length `target_dim`).
    void project(const float* in, float* out) const noexcept {
        for (size_t i = 0; i < target_dim; ++i) {
            out[i] = dot_product(components.data() + i * input_dim, in, input_dim);
        }
    }
};

}  // namespace oxnb::subbitq
