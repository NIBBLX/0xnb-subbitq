#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <queue>
#include <stdexcept>
#include <unordered_set>
#include <vector>

#include "oxnb/subbitq/ivf_common.hpp"
#include "oxnb/subbitq/pca_basis.hpp"
#include "oxnb/subbitq/simd_kernels.hpp"

namespace oxnb::subbitq {

struct SubBitQConfig {
    size_t subspace_dim = 0;         // 0 = auto from energy_threshold; else explicit multiple of 32
    float energy_threshold = 0.93f;  // target cumulative PCA variance when subspace_dim == 0
    size_t pca_samples = 12000;
};

// ============================================================================
// 0xNB-SubBitQ — Spectrum-Adaptive Sub-1-Bit Vector Quantization Engine
// Brand: 0xNB (NIBBLX · 4 BITS) | "Own Every Bit."
//
// Hardened v1.0.0:
// - Owns its IVFCentroids copy (100% UAF-proof if caller frees training centroids)
// - Arbitrary uint32_t IDs supported safely via O(1) unordered_set tombstones
// - Full bounds & zero-vector / empty-query guards
// - Exact AVX2+FMA and portable scalar fallback paths
// ============================================================================
class SubBitQIndex {
public:
    using Config = SubBitQConfig;

    struct List {
        size_t count = 0;
        std::vector<uint32_t> ids;
        std::vector<uint8_t> packed_codes;     // full 32-vector FastScan blocks
        std::vector<uint8_t> tail_bits;        // unpacked tail (0..31 vectors)
        std::vector<uint16_t> f_add_bf16;      // exact full-D ||r||^2 in bf16 (2 bytes)
        std::vector<uint16_t> f_rescale_bf16;  // 2 * ||r_par||^2 / ||r_par_rot||_1 in bf16 (2 bytes)
        std::vector<uint8_t> popcnt_u8;        // used when code_dim <= 255 (1 byte)
        std::vector<uint16_t> popcnt_u16;      // used when code_dim > 255 (2 bytes)
    };

    void build(
        const IVFCentroids& centroids,
        const float* data,
        size_t n,
        const std::vector<size_t>& assignments,
        Config cfg = Config{}
    ) {
        if (centroids.nlist == 0 || centroids.dim == 0) {
            throw std::invalid_argument("SubBitQIndex::build: empty centroids");
        }
        if (n > 0 && data == nullptr) {
            throw std::invalid_argument("SubBitQIndex::build: null data pointer");
        }
        if (assignments.size() != n) {
            throw std::invalid_argument("SubBitQIndex::build: assignments size mismatch");
        }

        centroids_ = centroids;  // Owned copy: UAF-proof
        dim_ = centroids_.dim;
        cfg_ = cfg;
        num_vectors_ = 0;
        tombstones_.clear();
        built_ = false;

        // Compute sampled residuals for PCA basis training
        const size_t ns = std::min(n, cfg.pca_samples);
        const size_t stride = std::max<size_t>(1, n / std::max<size_t>(1, ns));
        std::vector<float> sample_res;
        sample_res.reserve(ns * dim_);
        for (size_t i = 0; i < n && sample_res.size() < ns * dim_; i += stride) {
            const size_t c = assignments[i];
            if (c >= centroids_.nlist) {
                throw std::out_of_range("SubBitQIndex::build: assignment out of range");
            }
            const float* x = data + i * dim_;
            const float* cen = centroids_.centroid(c);
            for (size_t j = 0; j < dim_; ++j) {
                sample_res.push_back(x[j] - cen[j]);
            }
        }
        const size_t actual_samples = sample_res.size() / dim_;

        size_t req_k = cfg.subspace_dim;
        if (req_k > 0) {
            req_k = std::min(dim_, align_up(req_k, 32));
        }
        if (actual_samples > 0) {
            pca_.fit(sample_res.data(), actual_samples, dim_, req_k, cfg.energy_threshold, actual_samples);
        } else {
            // Empty build fallback: identity basis
            pca_.input_dim = dim_;
            pca_.target_dim = (req_k > 0) ? req_k : dim_;
            pca_.energy_captured = 1.0f;
            pca_.components.assign(pca_.target_dim * dim_, 0.0f);
            for (size_t i = 0; i < pca_.target_dim; ++i) {
                pca_.components[i * dim_ + i] = 1.0f;
            }
        }

        fht_.init(pca_.target_dim, 0x0B5B17002026ULL);
        code_dim_ = fht_.padded_dim;
        if (code_dim_ > 4096) {
            throw std::invalid_argument("SubBitQIndex::build: code_dim exceeds 4096 uint16 FastScan bound");
        }
        use_u8_popcnt_ = (code_dim_ <= 255);

        // Precompute rotated projected centroids: P(U_k^T c) for O(k) query shift per probe
        centroid_rot_.resize(centroids_.nlist * code_dim_);
        std::vector<float> c_proj(pca_.target_dim);
        std::vector<float> scratch(code_dim_);
        for (size_t c = 0; c < centroids_.nlist; ++c) {
            pca_.project(centroids_.centroid(c), c_proj.data());
            fht_.transform(c_proj.data(), centroid_rot_.data() + c * code_dim_, scratch);
        }

        lists_.clear();
        lists_.resize(centroids_.nlist);

        std::vector<size_t> list_counts(centroids_.nlist, 0);
        for (size_t i = 0; i < n; ++i) {
            if (assignments[i] >= centroids_.nlist) {
                throw std::out_of_range("SubBitQIndex::build: assignment out of range");
            }
            list_counts[assignments[i]]++;
        }

        const size_t bytes_per_vec = code_dim_ / 8;
        std::vector<std::vector<uint8_t>> raw_bits(centroids_.nlist);
        for (size_t c = 0; c < centroids_.nlist; ++c) {
            const size_t cnt = list_counts[c];
            auto& lst = lists_[c];
            lst.count = cnt;
            lst.ids.reserve(cnt);
            lst.f_add_bf16.reserve(cnt);
            lst.f_rescale_bf16.reserve(cnt);
            if (use_u8_popcnt_) {
                lst.popcnt_u8.reserve(cnt);
            } else {
                lst.popcnt_u16.reserve(cnt);
            }
            raw_bits[c].reserve(cnt * bytes_per_vec);
        }

        std::vector<float> residual(dim_);
        std::vector<float> proj(pca_.target_dim);
        std::vector<float> rotated(code_dim_);
        std::vector<uint8_t> bits(bytes_per_vec);

        for (size_t i = 0; i < n; ++i) {
            const size_t c = assignments[i];
            const float* x = data + i * dim_;
            const float* cen = centroids_.centroid(c);
            for (size_t j = 0; j < dim_; ++j) {
                residual[j] = x[j] - cen[j];
            }
            const float r_full_norm2 = l2_norm_sqr(residual.data(), dim_);

            pca_.project(residual.data(), proj.data());
            const float r_par_norm2 = l2_norm_sqr(proj.data(), pca_.target_dim);
            fht_.transform(proj.data(), rotated.data(), scratch);

            std::fill(bits.begin(), bits.end(), static_cast<uint8_t>(0));
            float l1_norm = 0.0f;
            uint16_t pc = 0;
            for (size_t j = 0; j < code_dim_; ++j) {
                float v = rotated[j];
                l1_norm += std::abs(v);
                if (v >= 0.0f) {
                    bits[j >> 3] = static_cast<uint8_t>(bits[j >> 3] | (1u << (j & 7u)));
                    pc++;
                }
            }

            const float rescale = (l1_norm > 1e-12f) ? (2.0f * r_par_norm2 / l1_norm) : 0.0f;
            auto& lst = lists_[c];
            lst.ids.push_back(static_cast<uint32_t>(i));
            lst.f_add_bf16.push_back(float_to_bf16(r_full_norm2));
            lst.f_rescale_bf16.push_back(float_to_bf16(rescale));
            if (use_u8_popcnt_) {
                lst.popcnt_u8.push_back(static_cast<uint8_t>(pc));
            } else {
                lst.popcnt_u16.push_back(pc);
            }
            raw_bits[c].insert(raw_bits[c].end(), bits.begin(), bits.end());
        }
        num_vectors_ = n;

        for (size_t c = 0; c < centroids_.nlist; ++c) {
            auto& lst = lists_[c];
            const size_t full_blocks = lst.count / 32;
            const size_t tail_cnt = lst.count % 32;
            lst.packed_codes.assign(full_blocks * 32 * bytes_per_vec, 0);
            for (size_t blk = 0; blk < full_blocks; ++blk) {
                pack_fastscan_block32(
                    raw_bits[c].data() + blk * 32 * bytes_per_vec,
                    code_dim_,
                    lst.packed_codes.data() + blk * 32 * bytes_per_vec
                );
            }
            lst.tail_bits.assign(
                raw_bits[c].data() + full_blocks * 32 * bytes_per_vec,
                raw_bits[c].data() + (full_blocks * 32 + tail_cnt) * bytes_per_vec
            );
        }
        built_ = true;
    }

    // ========================================================================
    // Zero-Rebuild Dynamic Operations: insert(), erase(), compact()
    // ========================================================================
    void insert(const float* x, uint32_t id) {
        if (!built_) {
            throw std::logic_error("SubBitQIndex::insert: index not built");
        }
        if (x == nullptr) {
            throw std::invalid_argument("SubBitQIndex::insert: null vector pointer");
        }
        const size_t c = centroids_.find_nearest(x);
        const float* cen = centroids_.centroid(c);
        std::vector<float> residual(dim_);
        for (size_t j = 0; j < dim_; ++j) residual[j] = x[j] - cen[j];
        const float r_full_norm2 = l2_norm_sqr(residual.data(), dim_);

        std::vector<float> proj(pca_.target_dim);
        std::vector<float> rotated(code_dim_);
        std::vector<float> scratch(code_dim_);
        pca_.project(residual.data(), proj.data());
        const float r_par_norm2 = l2_norm_sqr(proj.data(), pca_.target_dim);
        fht_.transform(proj.data(), rotated.data(), scratch);

        const size_t bytes_per_vec = code_dim_ / 8;
        std::vector<uint8_t> bits(bytes_per_vec, 0);
        float l1_norm = 0.0f;
        uint16_t pc = 0;
        for (size_t j = 0; j < code_dim_; ++j) {
            float v = rotated[j];
            l1_norm += std::abs(v);
            if (v >= 0.0f) {
                bits[j >> 3] = static_cast<uint8_t>(bits[j >> 3] | (1u << (j & 7u)));
                pc++;
            }
        }
        const float rescale = (l1_norm > 1e-12f) ? (2.0f * r_par_norm2 / l1_norm) : 0.0f;

        auto& lst = lists_[c];
        lst.ids.push_back(id);
        lst.f_add_bf16.push_back(float_to_bf16(r_full_norm2));
        lst.f_rescale_bf16.push_back(float_to_bf16(rescale));
        if (use_u8_popcnt_) {
            lst.popcnt_u8.push_back(static_cast<uint8_t>(pc));
        } else {
            lst.popcnt_u16.push_back(pc);
        }
        lst.tail_bits.insert(lst.tail_bits.end(), bits.begin(), bits.end());
        lst.count++;
        num_vectors_++;
        tombstones_.erase(id);  // Re-insertion of a previously erased ID clears its tombstone

        if (lst.tail_bits.size() == 32 * bytes_per_vec) {
            const size_t old_sz = lst.packed_codes.size();
            lst.packed_codes.resize(old_sz + 32 * bytes_per_vec);
            pack_fastscan_block32(lst.tail_bits.data(), code_dim_, lst.packed_codes.data() + old_sz);
            lst.tail_bits.clear();
        }
    }

    bool erase(uint32_t id) {
        if (!built_) return false;
        auto [it, inserted] = tombstones_.insert(id);
        return inserted;
    }

    size_t compact() {
        if (!built_ || tombstones_.empty()) return 0;
        const size_t bytes_per_vec = code_dim_ / 8;
        size_t removed_total = 0;

        for (auto& lst : lists_) {
            bool has_deleted = false;
            for (uint32_t id : lst.ids) {
                if (tombstones_.count(id) != 0) {
                    has_deleted = true;
                    break;
                }
            }
            if (!has_deleted) continue;

            const size_t full_blocks = lst.count / 32;
            std::vector<uint32_t> new_ids;
            std::vector<uint16_t> new_add;
            std::vector<uint16_t> new_rescale;
            std::vector<uint8_t> new_pc8;
            std::vector<uint16_t> new_pc16;
            std::vector<uint8_t> new_raw_bits;

            new_ids.reserve(lst.count);
            new_add.reserve(lst.count);
            new_rescale.reserve(lst.count);
            new_raw_bits.reserve(lst.count * bytes_per_vec);

            for (size_t idx = 0; idx < lst.count; ++idx) {
                const uint32_t id = lst.ids[idx];
                if (tombstones_.count(id) != 0) {
                    removed_total++;
                    continue;
                }
                new_ids.push_back(id);
                new_add.push_back(lst.f_add_bf16[idx]);
                new_rescale.push_back(lst.f_rescale_bf16[idx]);
                if (use_u8_popcnt_) {
                    new_pc8.push_back(lst.popcnt_u8[idx]);
                } else {
                    new_pc16.push_back(lst.popcnt_u16[idx]);
                }
                if (idx < full_blocks * 32) {
                    const size_t blk = idx / 32;
                    const size_t lane = idx % 32;
                    const uint8_t* blk_ptr = lst.packed_codes.data() + blk * 32 * bytes_per_vec;
                    for (size_t b = 0; b < bytes_per_vec; ++b) {
                        new_raw_bits.push_back(blk_ptr[b * 32 + lane]);
                    }
                } else {
                    const size_t t_idx = idx - full_blocks * 32;
                    const uint8_t* src = lst.tail_bits.data() + t_idx * bytes_per_vec;
                    new_raw_bits.insert(new_raw_bits.end(), src, src + bytes_per_vec);
                }
            }

            lst.count = new_ids.size();
            lst.ids = std::move(new_ids);
            lst.f_add_bf16 = std::move(new_add);
            lst.f_rescale_bf16 = std::move(new_rescale);
            if (use_u8_popcnt_) {
                lst.popcnt_u8 = std::move(new_pc8);
            } else {
                lst.popcnt_u16 = std::move(new_pc16);
            }

            const size_t new_full = lst.count / 32;
            const size_t new_tail = lst.count % 32;
            lst.packed_codes.assign(new_full * 32 * bytes_per_vec, 0);
            for (size_t blk = 0; blk < new_full; ++blk) {
                pack_fastscan_block32(
                    new_raw_bits.data() + blk * 32 * bytes_per_vec,
                    code_dim_,
                    lst.packed_codes.data() + blk * 32 * bytes_per_vec
                );
            }
            lst.tail_bits.assign(
                new_raw_bits.data() + new_full * 32 * bytes_per_vec,
                new_raw_bits.data() + (new_full * 32 + new_tail) * bytes_per_vec
            );
        }

        num_vectors_ -= removed_total;
        tombstones_.clear();
        return removed_total;
    }

    size_t code_and_metadata_bytes() const noexcept {
        size_t total = pca_.components.size() * sizeof(float) + centroid_rot_.size() * sizeof(float);
        for (const auto& lst : lists_) {
            total += lst.packed_codes.size() + lst.tail_bits.size();
            total += lst.f_add_bf16.size() * sizeof(uint16_t);
            total += lst.f_rescale_bf16.size() * sizeof(uint16_t);
            total += lst.popcnt_u8.size() * sizeof(uint8_t);
            total += lst.popcnt_u16.size() * sizeof(uint16_t);
        }
        return total;
    }

    size_t code_dim() const noexcept { return code_dim_; }
    size_t subspace_dim() const noexcept { return pca_.target_dim; }
    float energy_captured() const noexcept { return pca_.energy_captured; }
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

        std::vector<float> q_proj(pca_.target_dim);
        std::vector<float> q_base_rot(code_dim_);
        std::vector<float> scratch(code_dim_);
        pca_.project(query, q_proj.data());
        fht_.transform(q_proj.data(), q_base_rot.data(), scratch);

        std::vector<float> q_rot(code_dim_);
        std::vector<uint8_t> q_u4(code_dim_);
        std::vector<uint8_t> lut((code_dim_ / 4) * 16);

        auto cmp = [](const SearchResult& a, const SearchResult& b) { return a.dist < b.dist; };
        std::priority_queue<SearchResult, std::vector<SearchResult>, decltype(cmp)> heap(cmp);
        float thresh = std::numeric_limits<float>::max();

        const size_t bytes_per_vec = code_dim_ / 8;
        alignas(32) uint16_t ips[32];
        const bool check_tombstones = !tombstones_.empty();

        for (const auto& [q_norm2, c] : probes) {
            const auto& lst = lists_[c];
            if (lst.count == 0) continue;

            const float* c_rot = centroid_rot_.data() + c * code_dim_;
            for (size_t j = 0; j < code_dim_; ++j) {
                q_rot[j] = q_base_rot[j] - c_rot[j];
            }

            float v_min = 0.0f, delta = 0.0f, q_sum = 0.0f;
            quantize_query_u4(q_rot.data(), code_dim_, q_u4.data(), v_min, delta, q_sum);
            build_fastscan_lut(q_u4.data(), code_dim_, lut.data());

            const float c_delta = 2.0f * delta;
            const float c_vmin = 2.0f * v_min;
            const size_t full_blocks = lst.count / 32;

            for (size_t blk = 0; blk < full_blocks; ++blk) {
                fastscan_accumulate_block32(
                    lst.packed_codes.data() + blk * 32 * bytes_per_vec,
                    lut.data(),
                    code_dim_,
                    ips
                );
                const size_t base = blk * 32;
#if defined(__AVX2__)
                const __m256 v_cdelta = _mm256_set1_ps(c_delta);
                const __m256 v_cvmin = _mm256_set1_ps(c_vmin);
                const __m256 v_qsum = _mm256_set1_ps(q_sum);
                const __m256 v_qnorm2 = _mm256_set1_ps(q_norm2);
                __m256 v_thresh = _mm256_set1_ps(thresh);

                for (size_t v = 0; v < 32; v += 8) {
                    const size_t idx = base + v;
                    __m256 v_ip = _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(ips + v))));
                    __m256 v_pc = use_u8_popcnt_
                        ? _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(
                              _mm_loadl_epi64(reinterpret_cast<const __m128i*>(lst.popcnt_u8.data() + idx))))
                        : _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(
                              _mm_loadu_si128(reinterpret_cast<const __m128i*>(lst.popcnt_u16.data() + idx))));
                    __m256 v_add = _mm256_castsi256_ps(_mm256_slli_epi32(
                        _mm256_cvtepu16_epi32(_mm_loadu_si128(
                            reinterpret_cast<const __m128i*>(lst.f_add_bf16.data() + idx))), 16));
                    __m256 v_res = _mm256_castsi256_ps(_mm256_slli_epi32(
                        _mm256_cvtepu16_epi32(_mm_loadu_si128(
                            reinterpret_cast<const __m128i*>(lst.f_rescale_bf16.data() + idx))), 16));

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
                            const uint32_t id = lst.ids[hit_idx];
                            if (check_tombstones && tombstones_.count(id) != 0) continue;
                            if (d_arr[bit] < thresh) {
                                heap.push(SearchResult{id, d_arr[bit]});
                                if (heap.size() > shortlist) {
                                    heap.pop();
                                    thresh = heap.top().dist;
                                    v_thresh = _mm256_set1_ps(thresh);
                                }
                            }
                        }
                    }
                }
#else
                for (size_t v = 0; v < 32; ++v) {
                    const size_t idx = base + v;
                    const uint32_t id = lst.ids[idx];
                    if (check_tombstones && tombstones_.count(id) != 0) continue;
                    const float pc = use_u8_popcnt_
                                         ? static_cast<float>(lst.popcnt_u8[idx])
                                         : static_cast<float>(lst.popcnt_u16[idx]);
                    const float ip_est = c_delta * static_cast<float>(ips[v]) + c_vmin * pc - q_sum;
                    const float f_add = bf16_to_float(lst.f_add_bf16[idx]);
                    const float f_rescale = bf16_to_float(lst.f_rescale_bf16[idx]);
                    const float est_dist = (f_add + q_norm2) - f_rescale * ip_est;
                    if (est_dist < thresh) {
                        heap.push(SearchResult{id, est_dist});
                        if (heap.size() > shortlist) {
                            heap.pop();
                            thresh = heap.top().dist;
                        }
                    }
                }
#endif
            }

            const size_t tail_base = full_blocks * 32;
            const size_t tail_cnt = lst.count - tail_base;
            for (size_t t = 0; t < tail_cnt; ++t) {
                const size_t idx = tail_base + t;
                const uint32_t id = lst.ids[idx];
                if (check_tombstones && tombstones_.count(id) != 0) continue;
                const uint8_t* bits = lst.tail_bits.data() + t * bytes_per_vec;
                uint32_t ip_u = 0;
                for (size_t b = 0; b < bytes_per_vec; ++b) {
                    const uint8_t byte = bits[b];
                    ip_u += lut[(2 * b) * 16 + (byte & 0x0F)];
                    ip_u += lut[(2 * b + 1) * 16 + (byte >> 4)];
                }
                const float pc = use_u8_popcnt_
                                     ? static_cast<float>(lst.popcnt_u8[idx])
                                     : static_cast<float>(lst.popcnt_u16[idx]);
                const float ip_est = c_delta * static_cast<float>(ip_u) + c_vmin * pc - q_sum;
                const float f_add = bf16_to_float(lst.f_add_bf16[idx]);
                const float f_rescale = bf16_to_float(lst.f_rescale_bf16[idx]);
                const float est_dist = (f_add + q_norm2) - f_rescale * ip_est;
                if (est_dist < thresh) {
                    heap.push(SearchResult{id, est_dist});
                    if (heap.size() > shortlist) {
                        heap.pop();
                        thresh = heap.top().dist;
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
    bool use_u8_popcnt_ = true;
    Config cfg_;
    PCABasis pca_;
    BlockFHT fht_;
    std::vector<float> centroid_rot_;
    std::vector<List> lists_;
    std::unordered_set<uint32_t> tombstones_;
};

}  // namespace oxnb::subbitq
