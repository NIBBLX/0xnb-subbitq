#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

#include "oxnb/subbitq/ivf_common.hpp"
#include "oxnb/subbitq/pca_basis.hpp"
#include "oxnb/subbitq/rabitq_baseline.hpp"
#include "oxnb/subbitq/simd_kernels.hpp"
#include "oxnb/subbitq/subbitq_index.hpp"

using namespace oxnb::subbitq;

static void test_bf16_roundtrip() {
    const float vals[] = {0.0f, 1.0f, -1.0f, 123.45f, 150000.0f, 1e-6f, 3.1415926f};
    for (float v : vals) {
        uint16_t h = float_to_bf16(v);
        float out = bf16_to_float(h);
        if (v == 0.0f) {
            assert(out == 0.0f);
        } else {
            float rel = std::abs(out - v) / std::abs(v);
            assert(rel < 0.005f);
        }
    }
    std::cout << "[PASS 1/9] test_bf16_roundtrip\n";
}

static void test_block_fht_orthonormality() {
    std::mt19937 rng(123);
    std::normal_distribution<float> norm(0.0f, 1.0f);
    for (size_t d : {16UL, 32UL, 64UL, 96UL, 128UL, 192UL, 784UL}) {
        BlockFHT fht;
        fht.init(d, 0xCAFEBABEULL);
        std::vector<float> x(d), y(d);
        for (size_t i = 0; i < d; ++i) {
            x[i] = norm(rng);
            y[i] = norm(rng);
        }
        std::vector<float> rx(fht.padded_dim), ry(fht.padded_dim), scratch;
        fht.transform(x.data(), rx.data(), scratch);
        fht.transform(y.data(), ry.data(), scratch);

        float orig_norm = l2_norm_sqr(x.data(), d);
        float rot_norm = l2_norm_sqr(rx.data(), fht.padded_dim);
        assert(std::abs(orig_norm - rot_norm) / orig_norm < 1e-4f);

        float orig_dot = dot_product(x.data(), y.data(), d);
        float rot_dot = dot_product(rx.data(), ry.data(), fht.padded_dim);
        assert(std::abs(orig_dot - rot_dot) / (std::sqrt(orig_norm * l2_norm_sqr(y.data(), d)) + 1e-6f) < 1e-4f);
    }
    std::cout << "[PASS 2/9] test_block_fht_orthonormality\n";
}

static void test_fastscan_exact_equivalence() {
    std::mt19937 rng(777);
    for (size_t code_dim : {32UL, 64UL, 128UL, 192UL, 256UL, 800UL}) {
        const size_t bytes_per_vec = code_dim / 8;
        std::vector<uint8_t> flat_bits(32 * bytes_per_vec);
        for (auto& b : flat_bits) b = static_cast<uint8_t>(rng() & 0xFFu);

        std::vector<uint8_t> q_u4(code_dim);
        for (auto& q : q_u4) q = static_cast<uint8_t>(rng() % 16u);

        std::vector<uint8_t> packed(32 * bytes_per_vec);
        pack_fastscan_block32(flat_bits.data(), code_dim, packed.data());

        std::vector<uint8_t> lut((code_dim / 4) * 16);
        build_fastscan_lut(q_u4.data(), code_dim, lut.data());

        alignas(32) uint16_t simd_out[32];
        fastscan_accumulate_block32(packed.data(), lut.data(), code_dim, simd_out);

        for (size_t v = 0; v < 32; ++v) {
            uint16_t exact = 0;
            const uint8_t* vb = flat_bits.data() + v * bytes_per_vec;
            for (size_t j = 0; j < code_dim; ++j) {
                if ((vb[j >> 3] >> (j & 7u)) & 1u) {
                    exact = static_cast<uint16_t>(exact + q_u4[j]);
                }
            }
            assert(simd_out[v] == exact);
        }
    }
    std::cout << "[PASS 3/9] test_fastscan_exact_equivalence\n";
}

static void test_pca_orthonormality_and_energy() {
    const size_t n = 1000, d = 128;
    std::mt19937 rng(99);
    std::normal_distribution<float> g(0.0f, 1.0f);
    std::vector<float> X(n * d);
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < d; ++j) {
            X[i * d + j] = g(rng) * (j < 32 ? 10.0f : 0.5f);
        }
    }
    PCABasis pca;
    pca.fit(X.data(), n, d, 0, 0.95f, n);
    assert(pca.target_dim == 32);
    assert(pca.energy_captured > 0.95f);

    for (size_t i = 0; i < pca.target_dim; ++i) {
        for (size_t j = 0; j < pca.target_dim; ++j) {
            float dp = dot_product(pca.components.data() + i * d, pca.components.data() + j * d, d);
            float expected = (i == j) ? 1.0f : 0.0f;
            assert(std::abs(dp - expected) < 1e-3f);
        }
    }
    std::cout << "[PASS 4/9] test_pca_orthonormality_and_energy\n";
}

static void test_uaf_proof_owned_centroids() {
    const size_t n = 200, d = 64;
    std::mt19937 rng(11);
    std::normal_distribution<float> g(0.0f, 1.0f);
    std::vector<float> data(n * d);
    for (auto& v : data) v = g(rng);

    SubBitQIndex idx;
    RaBitQBaseline rab;
    {
        // Centroids go out of scope immediately after build()
        IVFCentroids temp_cen;
        temp_cen.train(data.data(), n, d, 4, 5, n, 7);
        std::vector<size_t> assign(n);
        for (size_t i = 0; i < n; ++i) assign[i] = temp_cen.find_nearest(data.data() + i * d);
        SubBitQConfig cfg;
        cfg.subspace_dim = 32;
        idx.build(temp_cen, data.data(), n, assign, cfg);
        rab.build(temp_cen, data.data(), n, assign);
    }
    // Search after temp_cen destroyed — must be 100% ASan-clean
    auto r1 = idx.search(data.data(), 5, 4);
    auto r2 = rab.search(data.data(), 5, 4);
    assert(r1.size() == 5);
    assert(r2.size() == 5);
    std::cout << "[PASS 5/9] test_uaf_proof_owned_centroids\n";
}

static void test_zero_vectors_and_edge_guards() {
    const size_t n = 64, d = 64;
    std::vector<float> zeros(n * d, 0.0f);
    IVFCentroids cen;
    cen.train(zeros.data(), n, d, 2, 3, n, 1);
    std::vector<size_t> assign(n, 0);

    SubBitQIndex idx;
    bool threw = false;
    try {
        idx.insert(zeros.data(), 1);
    } catch (const std::logic_error&) {
        threw = true;
    }
    assert(threw);

    idx.build(cen, zeros.data(), n, assign);
    assert(idx.search(zeros.data(), 0, 2).empty());
    assert(idx.search(zeros.data(), 5, 0).empty());
    assert(idx.search(nullptr, 5, 2).empty());
    auto res = idx.search(zeros.data(), 5, 2);
    assert(res.size() == 5);
    for (const auto& r : res) {
        assert(std::isfinite(r.dist));
    }
    std::cout << "[PASS 6/9] test_zero_vectors_and_edge_guards\n";
}

static void test_sparse_high_uint32_ids_and_reinsert() {
    const size_t n = 100, d = 64;
    std::mt19937 rng(55);
    std::normal_distribution<float> g(0.0f, 1.0f);
    std::vector<float> data(n * d);
    for (auto& v : data) v = g(rng);

    IVFCentroids cen;
    cen.train(data.data(), n, d, 4, 4, n, 3);
    std::vector<size_t> assign(n);
    for (size_t i = 0; i < n; ++i) assign[i] = cen.find_nearest(data.data() + i * d);

    SubBitQIndex idx;
    idx.build(cen, data.data(), n, assign);

    // Insert with huge sparse uint32_t ID (must not allocate 4GB tombstone array!)
    const uint32_t huge_id = 0xDEADBEEFu;
    std::vector<float> special(d, 7.5f);
    idx.insert(special.data(), huge_id);
    auto r1 = idx.search(special.data(), 5, 4);
    bool found = false;
    for (const auto& r : r1) if (r.id == huge_id) found = true;
    assert(found);

    assert(idx.erase(huge_id));
    auto r2 = idx.search(special.data(), 5, 4);
    for (const auto& r : r2) assert(r.id != huge_id);

    // Re-inserting same ID must clear tombstone
    idx.insert(special.data(), huge_id);
    auto r3 = idx.search(special.data(), 5, 4);
    found = false;
    for (const auto& r : r3) if (r.id == huge_id) found = true;
    assert(found);

    std::cout << "[PASS 7/9] test_sparse_high_uint32_ids_and_reinsert\n";
}

static void test_dynamic_stress_insert_erase_compact() {
    const size_t n = 400, d = 128;
    std::mt19937 rng(2026);
    std::normal_distribution<float> g(0.0f, 1.0f);
    std::vector<float> data(n * d);
    for (auto& v : data) v = g(rng);

    IVFCentroids cen;
    cen.train(data.data(), n, d, 8, 5, n, 42);
    std::vector<size_t> assign(n);
    for (size_t i = 0; i < n; ++i) assign[i] = cen.find_nearest(data.data() + i * d);

    SubBitQIndex idx;
    SubBitQConfig cfg;
    cfg.subspace_dim = 64;
    idx.build(cen, data.data(), n, assign, cfg);

    // Insert 500 more vectors (crosses multiple 32-vector FastScan block flushes!)
    std::vector<float> extra(500 * d);
    for (auto& v : extra) v = g(rng);
    for (uint32_t i = 0; i < 500; ++i) {
        idx.insert(extra.data() + static_cast<size_t>(i) * d, static_cast<uint32_t>(n) + i);
    }
    assert(idx.num_vectors() == 900);

    // Erase 250 vectors across both initial & inserted sets
    for (uint32_t i = 0; i < 250; ++i) {
        assert(idx.erase(i * 3));
    }
    size_t purged = idx.compact();
    assert(purged == 250);
    assert(idx.num_vectors() == 650);

    // Verify no erased ID appears in top-20 results
    auto res = idx.search(extra.data() + 10 * d, 20, 8);
    assert(res.size() == 20);
    for (const auto& r : res) {
        assert(!(r.id < 750 && r.id % 3 == 0));
    }
    std::cout << "[PASS 8/9] test_dynamic_stress_insert_erase_compact\n";
}

static void test_high_dim_u16_popcnt_path() {
    // Forces code_dim = 320 (> 255) to exercise uint16_t popcnt path
    const size_t n = 160, d = 320;
    std::mt19937 rng(314);
    std::normal_distribution<float> g(0.0f, 1.0f);
    std::vector<float> data(n * d);
    for (auto& v : data) v = g(rng);

    IVFCentroids cen;
    cen.train(data.data(), n, d, 4, 4, n, 9);
    std::vector<size_t> assign(n);
    for (size_t i = 0; i < n; ++i) assign[i] = cen.find_nearest(data.data() + i * d);

    SubBitQIndex idx;
    SubBitQConfig cfg;
    cfg.subspace_dim = 320;
    idx.build(cen, data.data(), n, assign, cfg);
    assert(idx.code_dim() == 320);

    auto res = idx.search(data.data(), 5, 4, data.data(), 20);
    assert(!res.empty() && res[0].id == 0);
    std::cout << "[PASS 9/9] test_high_dim_u16_popcnt_path\n";
}

int main() {
    test_bf16_roundtrip();
    test_block_fht_orthonormality();
    test_fastscan_exact_equivalence();
    test_pca_orthonormality_and_energy();
    test_uaf_proof_owned_centroids();
    test_zero_vectors_and_edge_guards();
    test_sparse_high_uint32_ids_and_reinsert();
    test_dynamic_stress_insert_erase_compact();
    test_high_dim_u16_popcnt_path();
    std::cout << "ALL 9/9 0xNB-SubBitQ UNIT, SECURITY & EDGE-CASE TESTS PASSED!\n";
    return 0;
}
