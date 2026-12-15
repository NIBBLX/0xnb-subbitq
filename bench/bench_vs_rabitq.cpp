#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>
#include <unordered_set>
#include <vector>

#include "oxnb/subbitq/fvecs_loader.hpp"
#include "oxnb/subbitq/ivf_common.hpp"
#include "oxnb/subbitq/rabitq_baseline.hpp"
#include "oxnb/subbitq/subbitq_index.hpp"

using namespace oxnb::subbitq;

struct BenchMetrics {
    std::string name;
    size_t code_dim = 0;
    double ram_mb = 0.0;
    double true_bits_per_dim = 0.0;
    double compression_vs_fp32 = 0.0;
    double build_ms = 0.0;
    double recall10_raw = 0.0;
    double qps_raw = 0.0;
    double recall10_rerank = 0.0;
    double qps_rerank = 0.0;
};

static double compute_recall10(
    const std::vector<std::vector<SearchResult>>& results,
    const IVecsDataset& gt
) {
    double total = 0.0;
    for (size_t q = 0; q < results.size(); ++q) {
        std::unordered_set<int32_t> truth;
        for (size_t j = 0; j < 10 && j < gt.k; ++j) {
            truth.insert(gt.row(q)[j]);
        }
        size_t hit = 0;
        for (size_t j = 0; j < results[q].size() && j < 10; ++j) {
            if (truth.count(static_cast<int32_t>(results[q][j].id))) hit++;
        }
        total += static_cast<double>(hit) / 10.0;
    }
    return total / static_cast<double>(results.size());
}

static void normalize_dataset(FVecsDataset& ds) {
    for (size_t i = 0; i < ds.count; ++i) {
        float* row = ds.row(i);
        float norm = std::sqrt(l2_norm_sqr(row, ds.dim));
        if (norm > 1e-12f) {
            float inv = 1.0f / norm;
            for (size_t j = 0; j < ds.dim; ++j) row[j] *= inv;
        }
    }
}

int main(int argc, char** argv) {
    if (argc < 5) {
        std::cerr << "Usage: " << argv[0]
                  << " <name> <base.fvecs> <query.fvecs> <gt.ivecs>"
                  << " [nlist=256] [nprobe=16] [num_queries=1000] [rerank_k=100] [subspace_k=0] [normalize=0]\n";
        return 1;
    }

    const std::string ds_name = argv[1];
    const std::string base_path = argv[2];
    const std::string query_path = argv[3];
    const std::string gt_path = argv[4];
    const size_t nlist = (argc > 5) ? static_cast<size_t>(std::stoul(argv[5])) : 256;
    const size_t nprobe = (argc > 6) ? static_cast<size_t>(std::stoul(argv[6])) : 16;
    const size_t num_queries = (argc > 7) ? static_cast<size_t>(std::stoul(argv[7])) : 1000;
    const size_t rerank_k = (argc > 8) ? static_cast<size_t>(std::stoul(argv[8])) : 100;
    const size_t subspace_k = (argc > 9) ? static_cast<size_t>(std::stoul(argv[9])) : 0;
    const bool do_norm = (argc > 10) ? (std::stoi(argv[10]) != 0) : false;

    auto base = load_fvecs(base_path);
    auto queries = load_fvecs(query_path, num_queries);
    auto gt = load_ivecs(gt_path, num_queries);

    if (do_norm) {
        normalize_dataset(base);
        normalize_dataset(queries);
    }

    const double fp32_bytes = static_cast<double>(base.count * base.dim * sizeof(float));
    std::cout << "\n=========================================================================================\n";
    std::cout << "  0xNB-SubBitQ vs RaBitQ (SIGMOD '24, Block-FHT + AVX2 FastScan) — Real Dataset Benchmark\n";
    std::cout << "  Dataset: " << ds_name << " | N=" << base.count << " | D=" << base.dim
              << " | Q=" << queries.count << " | nlist=" << nlist << " | nprobe=" << nprobe
              << " | rerank_k=" << rerank_k << "\n";
    std::cout << "  Raw FP32 Base Size: " << std::fixed << std::setprecision(2)
              << (fp32_bytes / (1024.0 * 1024.0)) << " MiB\n";
    std::cout << "=========================================================================================\n";

    // Train ONE shared IVF coarse quantizer for 100% controlled comparison
    IVFCentroids centroids;
    centroids.train(base.data.data(), base.count, base.dim, nlist, 8, 50000, 42);
    std::vector<size_t> assignments(base.count);
    for (size_t i = 0; i < base.count; ++i) {
        assignments[i] = centroids.find_nearest(base.row(i));
    }

    // 1. Build & benchmark RaBitQ Baseline
    BenchMetrics m_rabitq;
    m_rabitq.name = "RaBitQ (SIGMOD '24)";
    {
        auto t0 = std::chrono::steady_clock::now();
        RaBitQBaseline rabitq;
        rabitq.build(centroids, base.data.data(), base.count, assignments);
        auto t1 = std::chrono::steady_clock::now();
        m_rabitq.build_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        m_rabitq.code_dim = rabitq.code_dim();
        const double bytes = static_cast<double>(rabitq.code_and_metadata_bytes());
        m_rabitq.ram_mb = bytes / (1024.0 * 1024.0);
        m_rabitq.true_bits_per_dim = (bytes * 8.0) / static_cast<double>(base.count * base.dim);
        m_rabitq.compression_vs_fp32 = fp32_bytes / bytes;

        // Warmup
        for (size_t q = 0; q < std::min<size_t>(20, queries.count); ++q) {
            (void)rabitq.search(queries.row(q), 10, nprobe);
        }

        // Pure quantized (no raw FP32 rerank)
        std::vector<std::vector<SearchResult>> res_raw(queries.count);
        auto q0 = std::chrono::steady_clock::now();
        for (size_t q = 0; q < queries.count; ++q) {
            res_raw[q] = rabitq.search(queries.row(q), 10, nprobe);
        }
        auto q1 = std::chrono::steady_clock::now();
        double sec_raw = std::chrono::duration<double>(q1 - q0).count();
        m_rabitq.recall10_raw = compute_recall10(res_raw, gt) * 100.0;
        m_rabitq.qps_raw = static_cast<double>(queries.count) / sec_raw;

        // With exact L2 reranking on top-rerank_k
        std::vector<std::vector<SearchResult>> res_rr(queries.count);
        auto r0 = std::chrono::steady_clock::now();
        for (size_t q = 0; q < queries.count; ++q) {
            res_rr[q] = rabitq.search(queries.row(q), 10, nprobe, base.data.data(), rerank_k);
        }
        auto r1 = std::chrono::steady_clock::now();
        double sec_rr = std::chrono::duration<double>(r1 - r0).count();
        m_rabitq.recall10_rerank = compute_recall10(res_rr, gt) * 100.0;
        m_rabitq.qps_rerank = static_cast<double>(queries.count) / sec_rr;
    }

    // 2. Build & benchmark 0xNB-SubBitQ
    BenchMetrics m_subbit;
    m_subbit.name = "0xNB-SubBitQ (Ours)";
    float energy_cap = 0.0f;
    {
        auto t0 = std::chrono::steady_clock::now();
        SubBitQIndex subbit;
        SubBitQIndex::Config cfg;
        cfg.subspace_dim = subspace_k;
        cfg.energy_threshold = 0.93f;
        subbit.build(centroids, base.data.data(), base.count, assignments, cfg);
        auto t1 = std::chrono::steady_clock::now();
        m_subbit.build_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        m_subbit.code_dim = subbit.code_dim();
        energy_cap = subbit.energy_captured() * 100.0f;
        const double bytes = static_cast<double>(subbit.code_and_metadata_bytes());
        m_subbit.ram_mb = bytes / (1024.0 * 1024.0);
        m_subbit.true_bits_per_dim = (bytes * 8.0) / static_cast<double>(base.count * base.dim);
        m_subbit.compression_vs_fp32 = fp32_bytes / bytes;

        // Warmup
        for (size_t q = 0; q < std::min<size_t>(20, queries.count); ++q) {
            (void)subbit.search(queries.row(q), 10, nprobe);
        }

        // Pure quantized
        std::vector<std::vector<SearchResult>> res_raw(queries.count);
        auto q0 = std::chrono::steady_clock::now();
        for (size_t q = 0; q < queries.count; ++q) {
            res_raw[q] = subbit.search(queries.row(q), 10, nprobe);
        }
        auto q1 = std::chrono::steady_clock::now();
        double sec_raw = std::chrono::duration<double>(q1 - q0).count();
        m_subbit.recall10_raw = compute_recall10(res_raw, gt) * 100.0;
        m_subbit.qps_raw = static_cast<double>(queries.count) / sec_raw;

        // With exact L2 rerank
        std::vector<std::vector<SearchResult>> res_rr(queries.count);
        auto r0 = std::chrono::steady_clock::now();
        for (size_t q = 0; q < queries.count; ++q) {
            res_rr[q] = subbit.search(queries.row(q), 10, nprobe, base.data.data(), rerank_k);
        }
        auto r1 = std::chrono::steady_clock::now();
        double sec_rr = std::chrono::duration<double>(r1 - r0).count();
        m_subbit.recall10_rerank = compute_recall10(res_rr, gt) * 100.0;
        m_subbit.qps_rerank = static_cast<double>(queries.count) / sec_rr;
    }

    std::cout << std::left << std::setw(22) << "Engine"
              << std::right << std::setw(8) << "CodeD"
              << std::setw(10) << "RAM(MiB)"
              << std::setw(10) << "b/dim*"
              << std::setw(9) << "CompX"
              << std::setw(11) << "R@10(Raw)"
              << std::setw(10) << "QPS(Raw)"
              << std::setw(11) << "R@10(RR)"
              << std::setw(10) << "QPS(RR)" << "\n";
    std::cout << std::string(101, '-') << "\n";
    for (const auto& m : {m_rabitq, m_subbit}) {
        std::cout << std::left << std::setw(22) << m.name
                  << std::right << std::setw(8) << m.code_dim
                  << std::setw(10) << std::fixed << std::setprecision(2) << m.ram_mb
                  << std::setw(10) << std::setprecision(3) << m.true_bits_per_dim
                  << std::setw(8) << std::setprecision(1) << m.compression_vs_fp32 << "x"
                  << std::setw(10) << std::setprecision(2) << m.recall10_raw << "%"
                  << std::setw(10) << std::setprecision(1) << m.qps_raw
                  << std::setw(10) << std::setprecision(2) << m.recall10_rerank << "%"
                  << std::setw(10) << std::setprecision(1) << m.qps_rerank << "\n";
    }
    std::cout << "* b/dim includes ALL metadata (f_add + f_rescale + popcnt + PCA basis), zero hidden overhead.\n";
    std::cout << "  0xNB-SubBitQ PCA Energy Captured: " << std::setprecision(2) << energy_cap << "%\n";
    std::cout << "  RAM Reduction vs RaBitQ  : " << std::setprecision(2)
              << (m_rabitq.ram_mb / m_subbit.ram_mb) << "x smaller ("
              << ((1.0 - m_subbit.ram_mb / m_rabitq.ram_mb) * 100.0) << "% less RAM)\n";
    std::cout << "  QPS Speedup (Raw)        : " << std::setprecision(2)
              << (m_subbit.qps_raw / m_rabitq.qps_raw) << "x\n";
    std::cout << "  QPS Speedup (With Rerank): " << std::setprecision(2)
              << (m_subbit.qps_rerank / m_rabitq.qps_rerank) << "x\n";
    return 0;
}
