#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace oxnb::subbitq {

// ============================================================================
// BF16 compact metadata helpers (exact FP32 exponent range, zero F16C needed)
// ============================================================================
inline uint16_t float_to_bf16(float x) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t rounding_bias = 0x7FFFu + lsb;
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

inline float bf16_to_float(uint16_t h) noexcept {
    uint32_t u = static_cast<uint32_t>(h) << 16;
    float x = 0.0f;
    std::memcpy(&x, &u, sizeof(x));
    return x;
}

inline size_t next_pow2(size_t n) noexcept {
    if (n <= 1) return 1;
    return std::bit_ceil(n);
}

inline size_t align_up(size_t n, size_t alignment) noexcept {
    return ((n + alignment - 1) / alignment) * alignment;
}

// ============================================================================
// Exact L2 squared & dot product (AVX2+FMA with scalar fallback)
// ============================================================================
inline float l2_sqr(const float* a, const float* b, size_t dim) noexcept {
    size_t i = 0;
#if defined(__AVX2__)
    __m256 acc = _mm256_setzero_ps();
    for (; i + 8 <= dim; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        __m256 diff = _mm256_sub_ps(va, vb);
#if defined(__FMA__)
        acc = _mm256_fmadd_ps(diff, diff, acc);
#else
        acc = _mm256_add_ps(acc, _mm256_mul_ps(diff, diff));
#endif
    }
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, acc);
    float sum = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]) + (tmp[4] + tmp[5]) + (tmp[6] + tmp[7]);
#else
    float sum = 0.0f;
#endif
    for (; i < dim; ++i) {
        float d = a[i] - b[i];
        sum += d * d;
    }
    return sum;
}

inline float dot_product(const float* a, const float* b, size_t dim) noexcept {
    size_t i = 0;
#if defined(__AVX2__)
    __m256 acc = _mm256_setzero_ps();
    for (; i + 8 <= dim; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
#if defined(__FMA__)
        acc = _mm256_fmadd_ps(va, vb, acc);
#else
        acc = _mm256_add_ps(acc, _mm256_mul_ps(va, vb));
#endif
    }
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, acc);
    float sum = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]) + (tmp[4] + tmp[5]) + (tmp[6] + tmp[7]);
#else
    float sum = 0.0f;
#endif
    for (; i < dim; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

inline float l2_norm_sqr(const float* a, size_t dim) noexcept {
    return dot_product(a, a, dim);
}

// ============================================================================
// Fast Walsh-Hadamard Transform (Orthonormal, O(B log B))
// ============================================================================
inline void fwht_inplace(float* data, size_t block_len) noexcept {
    for (size_t len = 1; len < block_len; len <<= 1) {
        const size_t step = len << 1;
        for (size_t i = 0; i < block_len; i += step) {
            float* a = data + i;
            float* b = data + i + len;
            size_t j = 0;
#if defined(__AVX2__)
            for (; j + 8 <= len; j += 8) {
                __m256 va = _mm256_loadu_ps(a + j);
                __m256 vb = _mm256_loadu_ps(b + j);
                _mm256_storeu_ps(a + j, _mm256_add_ps(va, vb));
                _mm256_storeu_ps(b + j, _mm256_sub_ps(va, vb));
            }
#endif
            for (; j < len; ++j) {
                float u = a[j];
                float v = b[j];
                a[j] = u + v;
                b[j] = u - v;
            }
        }
    }
    const float inv_sqrt = 1.0f / std::sqrt(static_cast<float>(block_len));
    size_t i = 0;
#if defined(__AVX2__)
    __m256 scale = _mm256_set1_ps(inv_sqrt);
    for (; i + 8 <= block_len; i += 8) {
        __m256 v = _mm256_loadu_ps(data + i);
        _mm256_storeu_ps(data + i, _mm256_mul_ps(v, scale));
    }
#endif
    for (; i < block_len; ++i) {
        data[i] *= inv_sqrt;
    }
}

// Strictly orthonormal Block-FHT rotation supporting ANY multiple of 32
// (zero power-of-2 bloat; matches modern RaBitQ-Library v0.10 FHT/block!).
struct BlockFHT {
    static constexpr size_t kBlock = 32;
    size_t dim = 0;
    size_t padded_dim = 0;  // multiple of 32
    std::vector<float> signs1;
    std::vector<float> signs2;
    std::vector<size_t> perm;  // cross-block mixing bijection

    void init(size_t d, uint64_t seed = 0x0B5B17C0DEULL) {
        dim = d;
        padded_dim = align_up(std::max<size_t>(d, kBlock), kBlock);
        signs1.resize(padded_dim);
        signs2.resize(padded_dim);
        perm.resize(padded_dim);
        std::iota(perm.begin(), perm.end(), 0);

        uint64_t s = seed;
        auto next_u64 = [&]() -> uint64_t {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            return s * 0x2545F4914F6CDD1DULL;
        };
        for (size_t i = 0; i < padded_dim; ++i) {
            signs1[i] = (next_u64() & 1ULL) ? 1.0f : -1.0f;
            signs2[i] = (next_u64() & 1ULL) ? 1.0f : -1.0f;
        }
        // Fisher-Yates shuffle for global cross-block mixing
        for (size_t i = padded_dim - 1; i > 0; --i) {
            size_t j = static_cast<size_t>(next_u64() % (i + 1));
            std::swap(perm[i], perm[j]);
        }
    }

    void transform(const float* in, float* out, std::vector<float>& scratch) const noexcept {
        scratch.resize(padded_dim);
        for (size_t i = 0; i < dim; ++i) {
            scratch[i] = in[i] * signs1[i];
        }
        for (size_t i = dim; i < padded_dim; ++i) {
            scratch[i] = 0.0f;
        }
        for (size_t off = 0; off < padded_dim; off += kBlock) {
            fwht_inplace(scratch.data() + off, kBlock);
        }
        for (size_t i = 0; i < padded_dim; ++i) {
            out[i] = scratch[perm[i]] * signs2[i];
        }
        for (size_t off = 0; off < padded_dim; off += kBlock) {
            fwht_inplace(out + off, kBlock);
        }
    }
};

// ============================================================================
// 32-Vector Transposed AVX2 FastScan (4-bit LUT via vpshufb)
// Shared identically by RaBitQBaseline and 0xNB-SubBitQ for 100% fair comparison!
// ============================================================================
inline void pack_fastscan_block32(
    const uint8_t* flat_bits_32,  // 32 vectors, each `code_dim / 8` bytes
    size_t code_dim,              // multiple of 8
    uint8_t* packed_out           // size: 32 * (code_dim / 8) bytes
) noexcept {
    const size_t bytes_per_vec = code_dim / 8;
    for (size_t b = 0; b < bytes_per_vec; ++b) {
        uint8_t* dst = packed_out + b * 32;
        for (size_t v = 0; v < 32; ++v) {
            dst[v] = flat_bits_32[v * bytes_per_vec + b];
        }
    }
}

inline void build_fastscan_lut(
    const uint8_t* q_u4,
    size_t code_dim,
    uint8_t* lut_out  // size: (code_dim / 4) * 16 bytes
) noexcept {
    const size_t num_groups = code_dim / 4;
    for (size_t g = 0; g < num_groups; ++g) {
        const uint8_t q0 = q_u4[4 * g + 0];
        const uint8_t q1 = q_u4[4 * g + 1];
        const uint8_t q2 = q_u4[4 * g + 2];
        const uint8_t q3 = q_u4[4 * g + 3];
        uint8_t* t = lut_out + g * 16;
        t[0] = 0;
        t[1] = q0;
        t[2] = q1;
        t[3] = static_cast<uint8_t>(q0 + q1);
        t[4] = q2;
        t[5] = static_cast<uint8_t>(q2 + q0);
        t[6] = static_cast<uint8_t>(q2 + q1);
        t[7] = static_cast<uint8_t>(q2 + q0 + q1);
        t[8] = q3;
        t[9] = static_cast<uint8_t>(q3 + q0);
        t[10] = static_cast<uint8_t>(q3 + q1);
        t[11] = static_cast<uint8_t>(q3 + q0 + q1);
        t[12] = static_cast<uint8_t>(q3 + q2);
        t[13] = static_cast<uint8_t>(q3 + q2 + q0);
        t[14] = static_cast<uint8_t>(q3 + q2 + q1);
        t[15] = static_cast<uint8_t>(q3 + q2 + q0 + q1);
    }
}

inline void fastscan_accumulate_block32(
    const uint8_t* packed_codes,
    const uint8_t* lut,
    size_t code_dim,
    uint16_t* out_u16
) noexcept {
    const size_t bytes_per_vec = code_dim / 8;
#if defined(__AVX2__)
    const __m256i low_mask = _mm256_set1_epi8(0x0F);
    const __m256i zero = _mm256_setzero_si256();
    __m256i acc_lo = _mm256_setzero_si256();
    __m256i acc_hi = _mm256_setzero_si256();

    for (size_t b = 0; b < bytes_per_vec; ++b) {
        __m256i c = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(packed_codes + b * 32));
        __m256i lo_nib = _mm256_and_si256(c, low_mask);
        __m256i hi_nib = _mm256_and_si256(_mm256_srli_epi16(c, 4), low_mask);

        __m128i lut0_128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lut + (2 * b) * 16));
        __m128i lut1_128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lut + (2 * b + 1) * 16));
        __m256i lut0 = _mm256_broadcastsi128_si256(lut0_128);
        __m256i lut1 = _mm256_broadcastsi128_si256(lut1_128);

        __m256i r0 = _mm256_shuffle_epi8(lut0, lo_nib);
        __m256i r1 = _mm256_shuffle_epi8(lut1, hi_nib);
        __m256i sum8 = _mm256_add_epi8(r0, r1);

        acc_lo = _mm256_add_epi16(acc_lo, _mm256_unpacklo_epi8(sum8, zero));
        acc_hi = _mm256_add_epi16(acc_hi, _mm256_unpackhi_epi8(sum8, zero));
    }

    alignas(32) uint16_t tmp_lo[16];
    alignas(32) uint16_t tmp_hi[16];
    _mm256_store_si256(reinterpret_cast<__m256i*>(tmp_lo), acc_lo);
    _mm256_store_si256(reinterpret_cast<__m256i*>(tmp_hi), acc_hi);
    std::memcpy(out_u16 + 0, tmp_lo + 0, 8 * sizeof(uint16_t));
    std::memcpy(out_u16 + 8, tmp_hi + 0, 8 * sizeof(uint16_t));
    std::memcpy(out_u16 + 16, tmp_lo + 8, 8 * sizeof(uint16_t));
    std::memcpy(out_u16 + 24, tmp_hi + 8, 8 * sizeof(uint16_t));
#else
    std::fill(out_u16, out_u16 + 32, static_cast<uint16_t>(0));
    for (size_t b = 0; b < bytes_per_vec; ++b) {
        const uint8_t* c = packed_codes + b * 32;
        const uint8_t* lut0 = lut + (2 * b) * 16;
        const uint8_t* lut1 = lut + (2 * b + 1) * 16;
        for (size_t v = 0; v < 32; ++v) {
            uint8_t byte = c[v];
            out_u16[v] = static_cast<uint16_t>(out_u16[v] + lut0[byte & 0x0F] + lut1[byte >> 4]);
        }
    }
#endif
}

// Quantizes rotated query `q_rot` (length `code_dim`) into 4-bit integers [0..15].
inline void quantize_query_u4(
    const float* q_rot,
    size_t code_dim,
    uint8_t* q_u4,
    float& v_min_out,
    float& delta_out,
    float& q_sum_out
) noexcept {
    float vmin = q_rot[0];
    float vmax = q_rot[0];
    float qsum = 0.0f;
    for (size_t i = 0; i < code_dim; ++i) {
        float v = q_rot[i];
        if (v < vmin) vmin = v;
        if (v > vmax) vmax = v;
        qsum += v;
    }
    const float range = vmax - vmin;
    const float delta = (range > 1e-12f) ? (range / 15.0f) : 0.0f;
    const float inv_delta = (delta > 0.0f) ? (1.0f / delta) : 0.0f;
    for (size_t i = 0; i < code_dim; ++i) {
        float scaled = (q_rot[i] - vmin) * inv_delta;
        int iv = static_cast<int>(std::lround(scaled));
        if (iv < 0) iv = 0;
        if (iv > 15) iv = 15;
        q_u4[i] = static_cast<uint8_t>(iv);
    }
    v_min_out = vmin;
    delta_out = delta;
    q_sum_out = qsum;
}

}  // namespace oxnb::subbitq
