#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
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

static double recall10(
    const std::vector<std::vector<SearchResult>>& results,
    const IVecsDataset& gt
) {
    double total = 0.0;
    for (size_t q = 0; q < results.size(); ++q) {
        std::unordered_set<int32_t> truth;
        for (size_t j = 0; j < 10 && j < gt.k; ++j) truth.insert(gt.row(q)[j]);
        size_t hit = 0;
        for (size_t j = 0; j < results[q].size() && j < 10; ++j) {
            if (truth.count(static_cast<int32_t>(results[q][j].id))) hit++;
        }
        total += static_cast<double>(hit) / 10.0;
    }
    return (total / static_cast<double>(results.size())) * 100.0;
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

template <typename IndexT>
static std::pair<double, double> eval_rr(
    const IndexT& idx,
    const FVecsDataset& queries,
    const IVecsDataset& gt,
    const float* raw_data,
    size_t nprobe,
    size_t rerank_k
) {
    for (size_t q = 0; q < 20 && q < queries.count; ++q) {
        (void)idx.search(queries.row(q), 10, nprobe, raw_data, rerank_k);
    }
    std::vector<std::vector<SearchResult>> res(queries.count);
    auto t0 = std::chrono::steady_clock::now();
    for (size_t q = 0; q < queries.count; ++q) {
        res[q] = idx.search(queries.row(q), 10, nprobe, raw_data, rerank_k);
    }
    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();
    return {recall10(res, gt), static_cast<double>(queries.count) / sec};
}

static bool run_dataset(
    const std::string& name,
    const std::string& base_p,
    const std::string& query_p,
    const std::string& gt_p,
    size_t nlist,
    size_t nprobe,
    size_t num_q,
    size_t sub_k,
    bool do_norm,
    const std::vector<size_t>& rr_sweep
) {
    if (!std::filesystem::exists(base_p) || !std::filesystem::exists(query_p) || !std::filesystem::exists(gt_p)) {
        std::cout << "[SKIP] " << name << " (missing files in dataset dir)\n";
        return false;
    }

    auto base = load_fvecs(base_p);
    auto queries = load_fvecs(query_p, num_q);
    auto gt = load_ivecs(gt_p, num_q);
    if (do_norm) {
        normalize_dataset(base);
        normalize_dataset(queries);
    }

    IVFCentroids cen;
    cen.train(base.data.data(), base.count, base.dim, nlist, 8, 50000, 42);
    std::vector<size_t> assign(base.count);
    for (size_t i = 0; i < base.count; ++i) assign[i] = cen.find_nearest(base.row(i));

    RaBitQBaseline rabitq;
    rabitq.build(cen, base.data.data(), base.count, assign);

    SubBitQIndex subbit;
    SubBitQConfig cfg;
    cfg.subspace_dim = sub_k;
    subbit.build(cen, base.data.data(), base.count, assign, cfg);

    const double rab_mb = static_cast<double>(rabitq.code_and_metadata_bytes()) / (1024.0 * 1024.0);
    const double sub_mb = static_cast<double>(subbit.code_and_metadata_bytes()) / (1024.0 * 1024.0);

    std::cout << "\n=== EQUAL-RECALL PARETO: " << name << " (sub=" << sub_k << ") ===\n";
    std::cout << "  RAM: RaBitQ=" << std::fixed << std::setprecision(2) << rab_mb
              << " MiB vs 0xNB-SubBitQ=" << sub_mb << " MiB (" << (rab_mb / sub_mb) << "x smaller)\n";
    std::cout << std::left << std::setw(22) << "Engine"
              << std::right << std::setw(10) << "rerank_k"
              << std::setw(12) << "Recall@10"
              << std::setw(12) << "QPS" << "\n";
    std::cout << std::string(56, '-') << "\n";

    auto [r_base, q_base] = eval_rr(rabitq, queries, gt, base.data.data(), nprobe, 100);
    std::cout << std::left << std::setw(22) << "RaBitQ (SIGMOD '24)"
              << std::right << std::setw(10) << 100
              << std::setw(11) << std::setprecision(2) << r_base << "%"
              << std::setw(12) << std::setprecision(1) << q_base << "\n";

    for (size_t rr : rr_sweep) {
        auto [r_sub, q_sub] = eval_rr(subbit, queries, gt, base.data.data(), nprobe, rr);
        std::cout << std::left << std::setw(22) << "0xNB-SubBitQ (Ours)"
                  << std::right << std::setw(10) << rr
                  << std::setw(11) << std::setprecision(2) << r_sub << "%"
                  << std::setw(12) << std::setprecision(1) << q_sub
                  << "  (" << std::setprecision(2) << (q_sub / q_base) << "x QPS)\n";
    }
    return true;
}

int main(int argc, char** argv) {
    const std::string DS = (argc > 1) ? argv[1] : "/tmp/ann_datasets";
    std::cout << "0xNB-SubBitQ v1.0.0 — Equal-Recall Pareto Benchmark Suite\n";
    std::cout << "Dataset directory: " << DS << "\n";

    size_t ran = 0;
    ran += run_dataset("Fashion-MNIST-784", DS + "/fmnist784_base.fvecs", DS + "/fmnist784_query.fvecs",
                       DS + "/fmnist784_gt.ivecs", 128, 16, 1000, 128, false, {100, 150, 200});
    ran += run_dataset("SIFT-1M", DS + "/sift1m_base.fvecs", DS + "/sift1m_query.fvecs",
                       DS + "/sift1m_gt.ivecs", 512, 32, 1000, 96, false, {100, 140, 170, 200});
    ran += run_dataset("SIFT-1M (Full-D BF16)", DS + "/sift1m_base.fvecs", DS + "/sift1m_query.fvecs",
                       DS + "/sift1m_gt.ivecs", 512, 32, 1000, 128, false, {100});
    ran += run_dataset("GloVe-100 (Angular)", DS + "/glove100_base.fvecs", DS + "/glove100_query.fvecs",
                       DS + "/glove100_gt.ivecs", 512, 32, 1000, 96, true, {100, 150, 200});

    if (ran == 0) {
        std::cerr << "\nNo dataset files found in " << DS
                  << "\nRun: ./tools/download_datasets.py " << DS << "\n";
        return 1;
    }
    return 0;
}
