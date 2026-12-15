#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <queue>
#include <stdexcept>
#include <vector>

#include "oxnb/subbitq/ivf_common.hpp"
#include "oxnb/subbitq/simd_kernels.hpp"

namespace oxnb::subbitq {

// ============================================================================
// Faithful SIGMOD '24 RaBitQ Baseline (Block-FHT + 32-vec AVX2 FastScan +
// 8-wide AVX2 movemask pruning + float32 metadata)
// Hardened: owns its IVFCentroids copy (UAF-proof) and validates all inputs.
// ============================================================================
class RaBitQBaseline {
public:
    struct List {
        size_t count = 0;
        std::vector<uint32_t> ids;
        std::vector<uint8_t> packed_codes;  // num_blocks * 32 * (code_dim / 8)
        std::vector<float> f_add;           // ||r||^2
        std::vector<float> f_rescale;       // 2 * ||r||^2 / ||r_rot||_1
        std::vector<float> popcnt;          // popcount(b)
    };

    void build(
        const IVFCentroids& centroids,
        const float* data,
        size_t n,
        const std::vector<size_t>& assignments
    ) {
        if (centroids.nlist == 0 || centroids.dim == 0) {
            throw std::invalid_argument("RaBitQBaseline::build: empty centroids");
        }
        if (n > 0 && data == nullptr) {
            throw std::invalid_argument("RaBitQBaseline::build: null data pointer");
        }
        if (assignments.size() != n) {
            throw std::invalid_argument("RaBitQBaseline::build: assignments size mismatch");
        }

        centroids_ = centroids;  // Owned copy: UAF-proof
        dim_ = centroids_.dim;
        fht_.init(dim_, 0x5241424954512024ULL);
        code_dim_ = fht_.padded_dim;
        if (code_dim_ > 4096) {
            throw std::invalid_argument("RaBitQBaseline::build: code_dim exceeds 4096 uint16 FastScan bound");
        }
        num_vectors_ = n;

        lists_.clear();
        lists_.resize(centroids_.nlist);

        for (size_t i = 0; i < n; ++i) {
            if (assignments[i] >= centroids_.nlist) {
                throw std::out_of_range("RaBitQBaseline::build: assignment out of range");
            }
            lists_[assignments[i]].count++;
        }

        const size_t bytes_per_vec = code_dim_ / 8;
        std::vector<std::vector<uint8_t>> raw_bits(centroids_.nlist);
        for (size_t c = 0; c < centroids_.nlist; ++c) {
            const size_t cnt = lists_[c].count;
            lists_[c].ids.reserve(cnt);
            lists_[c].f_add.reserve(cnt);
            lists_[c].f_rescale.reserve(cnt);
            lists_[c].popcnt.reserve(cnt);
            raw_bits[c].reserve(cnt * bytes_per_vec);
        }

        std::vector<float> residual(dim_);
        std::vector<float> rotated(code_dim_);
        std::vector<float> scratch(code_dim_);
        std::vector<uint8_t> bits(bytes_per_vec);

        for (size_t i = 0; i < n; ++i) {
            const size_t c = assignments[i];
            const float* x = data + i * dim_;
            const float* cen = centroids_.centroid(c);
            for (size_t j = 0; j < dim_; ++j) {
                residual[j] = x[j] - cen[j];
            }
            const float r_norm2 = l2_norm_sqr(residual.data(), dim_);
            fht_.transform(residual.data(), rotated.data(), scratch);

            std::fill(bits.begin(), bits.end(), static_cast<uint8_t>(0));
            float l1_norm = 0.0f;
            uint32_t pc = 0;
            for (size_t j = 0; j < code_dim_; ++j) {
                float v = rotated[j];
                l1_norm += std::abs(v);
                if (v >= 0.0f) {
                    bits[j >> 3] = static_cast<uint8_t>(bits[j >> 3] | (1u << (j & 7u)));
                    pc++;
                }
            }

            float rescale = (l1_norm > 1e-12f) ? (2.0f * r_norm2 / l1_norm) : 0.0f;
            auto& lst = lists_[c];
            lst.ids.push_back(static_cast<uint32_t>(i));
            lst.f_add.push_back(r_norm2);
            lst.f_rescale.push_back(rescale);
            lst.popcnt.push_back(static_cast<float>(pc));
            raw_bits[c].insert(raw_bits[c].end(), bits.begin(), bits.end());
        }

        std::vector<uint8_t> block_in(32 * bytes_per_vec);
        for (size_t c = 0; c < centroids_.nlist; ++c) {
            auto& lst = lists_[c];
            const size_t cnt = lst.count;
            const size_t nblocks = (cnt + 31) / 32;
            lst.packed_codes.assign(nblocks * 32 * bytes_per_vec, 0);
            for (size_t blk = 0; blk < nblocks; ++blk) {
                const size_t base = blk * 32;
                const size_t take = std::min<size_t>(32, cnt - base);
                std::fill(block_in.begin(), block_in.end(), static_cast<uint8_t>(0));
                std::memcpy(block_in.data(), raw_bits[c].data() + base * bytes_per_vec, take * bytes_per_vec);
                pack_fastscan_block32(
                    block_in.data(),
                    code_dim_,
                    lst.packed_codes.data() + blk * 32 * bytes_per_vec
                );
            }
        }
        built_ = true;
    }

    size_t code_and_metadata_bytes() const noexcept {
        size_t total = 0;
        for (const auto& lst : lists_) {
            total += lst.packed_codes.size();
            total += lst.f_add.size() * sizeof(float);
            total += lst.f_rescale.size() * sizeof(float);
            total += lst.popcnt.size() * sizeof(float);
        }
        return total;
    }

    size_t code_dim() const noexcept { return code_dim_; }
    size_t num_vectors() const noexcept { return num_vectors_; }

    std::vector<SearchResult> search(
        const float* query,
        size_t k,
        size_t nprobe,
        const float* raw_data = nullptr,
        size_t rerank_k = 0
    ) const {
        if (!built_ || query == nullptr || k == 0 || nprobe == 0 || num_vectors_ == 0) {
            return {};
        }
        const size_t shortlist = (raw_data != nullptr && rerank_k > k) ? rerank_k : k;

        std::vector<std::pair<float, size_t>> probes;
        centroids_.find_top_nprobe(query, nprobe, probes);

        std::vector<float> q_res(dim_);
        std::vector<float> q_rot(code_dim_);
        std::vector<float> scratch(code_dim_);
        std::vector<uint8_t> q_u4(code_dim_);
        std::vector<uint8_t> lut((code_dim_ / 4) * 16);

        auto cmp = [](const SearchResult& a, const SearchResult& b) { return a.dist < b.dist; };
        std::priority_queue<SearchResult, std::vector<SearchResult>, decltype(cmp)> heap(cmp);
        float thresh = std::numeric_limits<float>::max();

        const size_t bytes_per_vec = code_dim_ / 8;
        alignas(32) uint16_t ips[32];

        for (const auto& [q_norm2, c] : probes) {
            const auto& lst = lists_[c];
            if (lst.count == 0) continue;

            const float* cen = centroids_.centroid(c);
            for (size_t j = 0; j < dim_; ++j) {
                q_res[j] = query[j] - cen[j];
            }
            fht_.transform(q_res.data(), q_rot.data(), scratch);

            float v_min = 0.0f, delta = 0.0f, q_sum = 0.0f;
            quantize_query_u4(q_rot.data(), code_dim_, q_u4.data(), v_min, delta, q_sum);
            build_fastscan_lut(q_u4.data(), code_dim_, lut.data());

            const float c_delta = 2.0f * delta;
            const float c_vmin = 2.0f * v_min;
            const size_t nblocks = (lst.count + 31) / 32;

            for (size_t blk = 0; blk < nblocks; ++blk) {
                fastscan_accumulate_block32(
                    lst.packed_codes.data() + blk * 32 * bytes_per_vec,
                    lut.data(),
                    code_dim_,
                    ips
                );
                const size_t base = blk * 32;
                const size_t take = std::min<size_t>(32, lst.count - base);
#if defined(__AVX2__)
                if (take == 32) {
                    const __m256 v_cdelta = _mm256_set1_ps(c_delta);
                    const __m256 v_cvmin = _mm256_set1_ps(c_vmin);
                    const __m256 v_qsum = _mm256_set1_ps(q_sum);
                    const __m256 v_qnorm2 = _mm256_set1_ps(q_norm2);
                    __m256 v_thresh = _mm256_set1_ps(thresh);
                    for (size_t v = 0; v < 32; v += 8) {
                        const size_t idx = base + v;
                        __m256 v_ip = _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(
                            _mm_loadu_si128(reinterpret_cast<const __m128i*>(ips + v))));
                        __m256 v_pc = _mm256_loadu_ps(lst.popcnt.data() + idx);
                        __m256 v_add = _mm256_loadu_ps(lst.f_add.data() + idx);
                        __m256 v_res = _mm256_loadu_ps(lst.f_rescale.data() + idx);
                        __m256 v_ip_est = _mm256_sub_ps(
                            _mm256_add_ps(_mm256_mul_ps(v_cdelta, v_ip), _mm256_mul_ps(v_cvmin, v_pc)),
                            v_qsum);
                        __m256 v_dist = _mm256_sub_ps(
                            _mm256_add_ps(v_add, v_qnorm2),
                            _mm256_mul_ps(v_res, v_ip_est));
                        int mask = _mm256_movemask_ps(_mm256_cmp_ps(v_dist, v_thresh, _CMP_LT_OQ));
                        if (mask != 0) {
                            alignas(32) float d_arr[8];
                            _mm256_store_ps(d_arr, v_dist);
                            while (mask != 0) {
                                int bit = __builtin_ctz(static_cast<unsigned int>(mask));
                                mask &= (mask - 1);
                                const size_t hit_idx = idx + static_cast<size_t>(bit);
                                if (d_arr[bit] < thresh) {
                                    heap.push(SearchResult{lst.ids[hit_idx], d_arr[bit]});
                                    if (heap.size() > shortlist) {
                                        heap.pop();
                                        thresh = heap.top().dist;
                                        v_thresh = _mm256_set1_ps(thresh);
                                    }
                                }
                            }
                        }
                    }
                    continue;
                }
#endif
                for (size_t v = 0; v < take; ++v) {
                    const size_t idx = base + v;
                    const float ip_est = c_delta * static_cast<float>(ips[v]) + c_vmin * lst.popcnt[idx] - q_sum;
                    const float est_dist = (lst.f_add[idx] + q_norm2) - lst.f_rescale[idx] * ip_est;
                    if (est_dist < thresh) {
                        heap.push(SearchResult{lst.ids[idx], est_dist});
                        if (heap.size() > shortlist) {
                            heap.pop();
                            thresh = heap.top().dist;
                        }
                    }
                }
            }
        }

        std::vector<SearchResult> results;
        results.reserve(heap.size());
        while (!heap.empty()) {
            results.push_back(heap.top());
            heap.pop();
        }

        if (raw_data != nullptr && rerank_k > 0) {
            for (auto& r : results) {
                r.dist = l2_sqr(query, raw_data + static_cast<size_t>(r.id) * dim_, dim_);
            }
        }

        std::sort(results.begin(), results.end(), [](const SearchResult& a, const SearchResult& b) {
            return a.dist < b.dist;
        });
        if (results.size() > k) results.resize(k);
        return results;
    }

private:
    bool built_ = false;
    IVFCentroids centroids_;
    size_t dim_ = 0;
    size_t code_dim_ = 0;
    size_t num_vectors_ = 0;
    BlockFHT fht_;
    std::vector<List> lists_;
};

}  // namespace oxnb::subbitq
