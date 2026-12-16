#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

#include "oxnb/subbitq/simd_kernels.hpp"

namespace oxnb::subbitq {

struct SearchResult {
    uint32_t id = 0;
    float dist = 0.0f;
};

// Shared IVF coarse quantizer (k-means++ trained once and shared identically
// between RaBitQBaseline and 0xNB-SubBitQ for 100% controlled comparison).
struct IVFCentroids {
    size_t nlist = 0;
    size_t dim = 0;
    std::vector<float> centroids;  // nlist x dim

    const float* centroid(size_t c) const noexcept { return centroids.data() + c * dim; }

    void train(
        const float* data,
        size_t n,
        size_t d,
        size_t num_clusters,
        size_t iters = 10,
        size_t max_train = 65536,
        uint64_t seed = 42
    ) {
        dim = d;
        nlist = std::min(num_clusters, n);
        centroids.resize(nlist * dim);
        if (nlist == 0 || dim == 0) return;

        // Subsample training points uniformly
        const size_t nt = std::min(n, max_train);
        std::vector<size_t> train_idx;
        train_idx.reserve(nt);
        const size_t stride = std::max<size_t>(1, n / nt);
        for (size_t i = 0; i < n && train_idx.size() < nt; i += stride) {
            train_idx.push_back(i);
        }
        const size_t m = train_idx.size();

        std::mt19937_64 rng(seed);
        // k-means++ seeding (fast approximate on first min(m, 8192) points)
        const size_t seed_pool = std::min<size_t>(m, 8192);
        std::uniform_int_distribution<size_t> dist_init(0, seed_pool - 1);
        size_t first = dist_init(rng);
        std::copy_n(data + train_idx[first] * dim, dim, centroids.data());

        std::vector<float> min_d2(seed_pool, std::numeric_limits<float>::max());
        for (size_t c = 1; c < nlist; ++c) {
            const float* last_c = centroid(c - 1);
            double sum_d2 = 0.0;
            for (size_t i = 0; i < seed_pool; ++i) {
                float d2 = l2_sqr(data + train_idx[i] * dim, last_c, dim);
                if (d2 < min_d2[i]) min_d2[i] = d2;
                sum_d2 += static_cast<double>(min_d2[i]);
            }
            size_t chosen = c % seed_pool;
            if (sum_d2 > 0.0) {
                std::uniform_real_distribution<double> u(0.0, sum_d2);
                double target = u(rng);
                double acc = 0.0;
                for (size_t i = 0; i < seed_pool; ++i) {
                    acc += static_cast<double>(min_d2[i]);
                    if (acc >= target) {
                        chosen = i;
                        break;
                    }
                }
            }
            std::copy_n(data + train_idx[chosen] * dim, dim, centroids.data() + c * dim);
        }

        // Lloyd iterations
        std::vector<float> sums(nlist * dim);
        std::vector<size_t> counts(nlist);
        for (size_t it = 0; it < iters; ++it) {
            std::fill(sums.begin(), sums.end(), 0.0f);
            std::fill(counts.begin(), counts.end(), 0);
            for (size_t i = 0; i < m; ++i) {
                const float* v = data + train_idx[i] * dim;
                size_t best_c = find_nearest(v);
                counts[best_c]++;
                float* dst = sums.data() + best_c * dim;
                for (size_t j = 0; j < dim; ++j) dst[j] += v[j];
            }
            for (size_t c = 0; c < nlist; ++c) {
                if (counts[c] > 0) {
                    float inv = 1.0f / static_cast<float>(counts[c]);
                    float* dst = centroids.data() + c * dim;
                    const float* src = sums.data() + c * dim;
                    for (size_t j = 0; j < dim; ++j) dst[j] = src[j] * inv;
                }
            }
        }
    }

    size_t find_nearest(const float* v) const noexcept {
        size_t best = 0;
        float best_d = std::numeric_limits<float>::max();
        for (size_t c = 0; c < nlist; ++c) {
            float d = l2_sqr(v, centroid(c), dim);
            if (d < best_d) {
                best_d = d;
                best = c;
            }
        }
        return best;
    }

    void find_top_nprobe(const float* q, size_t nprobe, std::vector<std::pair<float, size_t>>& out) const {
        out.resize(nlist);
        for (size_t c = 0; c < nlist; ++c) {
            out[c] = {l2_sqr(q, centroid(c), dim), c};
        }
        const size_t k = std::min(nprobe, nlist);
        std::partial_sort(out.begin(), out.begin() + static_cast<std::ptrdiff_t>(k), out.end());
        out.resize(k);
    }

    // Coarse probing for Maximum Inner Product Search (returns {-dot(q, c), c})
    void find_top_nprobe_ip(const float* q, size_t nprobe, std::vector<std::pair<float, size_t>>& out) const {
        out.resize(nlist);
        for (size_t c = 0; c < nlist; ++c) {
            out[c] = {-dot_product(q, centroid(c), dim), c};
        }
        const size_t k = std::min(nprobe, nlist);
        std::partial_sort(out.begin(), out.begin() + static_cast<std::ptrdiff_t>(k), out.end());
        out.resize(k);
    }
};

}  // namespace oxnb::subbitq
