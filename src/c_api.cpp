#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_set>
#include <vector>

#include "oxnb/subbitq/subbitq_index.hpp"

using oxnb::subbitq::Metric;
using oxnb::subbitq::SearchResult;
using oxnb::subbitq::SubBitQConfig;
using oxnb::subbitq::SubBitQIndex;

extern "C" {

struct oxnb_index_t {
    SubBitQIndex index;
    std::string last_error;
};

oxnb_index_t* oxnb_create(void) {
    try {
        return new oxnb_index_t();
    } catch (...) {
        return nullptr;
    }
}

void oxnb_destroy(oxnb_index_t* handle) {
    delete handle;
}

const char* oxnb_last_error(const oxnb_index_t* handle) {
    if (!handle) return "null handle";
    return handle->last_error.c_str();
}

int oxnb_build_auto(
    oxnb_index_t* handle,
    const float* data,
    size_t n,
    size_t dim,
    size_t nlist,
    uint8_t metric,
    size_t subspace_dim,
    float energy_threshold,
    size_t pca_samples,
    size_t kmeans_iters,
    uint64_t seed
) {
    if (!handle) return -1;
    try {
        if (metric > 2) {
            handle->last_error = "invalid metric (expected 0=L2, 1=Cosine, 2=InnerProduct)";
            return -2;
        }
        SubBitQConfig cfg;
        cfg.subspace_dim = subspace_dim;
        cfg.energy_threshold = energy_threshold;
        cfg.pca_samples = pca_samples;
        cfg.metric = static_cast<Metric>(metric);
        handle->index.build_auto(data, n, dim, nlist, cfg, kmeans_iters, seed);
        handle->last_error.clear();
        return 0;
    } catch (const std::exception& e) {
        handle->last_error = e.what();
        return -1;
    } catch (...) {
        handle->last_error = "unknown error in oxnb_build_auto";
        return -1;
    }
}

int oxnb_insert(oxnb_index_t* handle, const float* vec, uint32_t id) {
    if (!handle) return -1;
    try {
        handle->index.insert(vec, id);
        handle->last_error.clear();
        return 0;
    } catch (const std::exception& e) {
        handle->last_error = e.what();
        return -1;
    }
}

int oxnb_erase(oxnb_index_t* handle, uint32_t id) {
    if (!handle) return -1;
    return handle->index.erase(id) ? 1 : 0;
}

size_t oxnb_compact(oxnb_index_t* handle) {
    if (!handle) return 0;
    return handle->index.compact();
}

int oxnb_search_batch(
    const oxnb_index_t* handle,
    const float* queries,
    size_t nq,
    size_t k,
    size_t nprobe,
    size_t num_threads,
    const float* raw_data,
    size_t rerank_k,
    int64_t* out_ids,
    float* out_dists
) {
    if (!handle || !queries || !out_ids || !out_dists) return -1;
    try {
        auto batch = handle->index.search_batch(queries, nq, k, nprobe, num_threads, raw_data, rerank_k);
        for (size_t i = 0; i < nq; ++i) {
            const auto& res = batch[i];
            for (size_t j = 0; j < k; ++j) {
                if (j < res.size()) {
                    out_ids[i * k + j] = static_cast<int64_t>(res[j].id);
                    out_dists[i * k + j] = res[j].dist;
                } else {
                    out_ids[i * k + j] = -1;
                    out_dists[i * k + j] = std::numeric_limits<float>::infinity();
                }
            }
        }
        return 0;
    } catch (...) {
        return -1;
    }
}

int oxnb_search_filtered(
    const oxnb_index_t* handle,
    const float* query,
    size_t k,
    size_t nprobe,
    const uint32_t* allowed_ids,
    size_t num_allowed,
    const float* raw_data,
    size_t rerank_k,
    int64_t* out_ids,
    float* out_dists
) {
    if (!handle || !query || !out_ids || !out_dists) return -1;
    try {
        std::unordered_set<uint32_t> allow_set;
        allow_set.reserve(num_allowed * 2 + 1);
        for (size_t i = 0; i < num_allowed; ++i) {
            allow_set.insert(allowed_ids[i]);
        }
        auto res = handle->index.search_filtered(
            query,
            k,
            nprobe,
            [&](uint32_t id) noexcept { return allow_set.count(id) != 0; },
            raw_data,
            rerank_k
        );
        for (size_t j = 0; j < k; ++j) {
            if (j < res.size()) {
                out_ids[j] = static_cast<int64_t>(res[j].id);
                out_dists[j] = res[j].dist;
            } else {
                out_ids[j] = -1;
                out_dists[j] = std::numeric_limits<float>::infinity();
            }
        }
        return 0;
    } catch (...) {
        return -1;
    }
}

int oxnb_save(const oxnb_index_t* handle, const char* path) {
    if (!handle || !path) return -1;
    try {
        handle->index.save(std::string(path));
        return 0;
    } catch (...) {
        return -1;
    }
}

int oxnb_load(oxnb_index_t* handle, const char* path) {
    if (!handle || !path) return -1;
    try {
        handle->index.load(std::string(path));
        handle->last_error.clear();
        return 0;
    } catch (const std::exception& e) {
        handle->last_error = e.what();
        return -1;
    } catch (...) {
        handle->last_error = "unknown error in oxnb_load";
        return -1;
    }
}

size_t oxnb_num_vectors(const oxnb_index_t* handle) {
    return handle ? handle->index.num_vectors() : 0;
}

size_t oxnb_dim(const oxnb_index_t* handle) {
    return handle ? handle->index.dim() : 0;
}

size_t oxnb_code_dim(const oxnb_index_t* handle) {
    return handle ? handle->index.code_dim() : 0;
}

size_t oxnb_subspace_dim(const oxnb_index_t* handle) {
    return handle ? handle->index.subspace_dim() : 0;
}

size_t oxnb_memory_bytes(const oxnb_index_t* handle) {
    return handle ? handle->index.code_and_metadata_bytes() : 0;
}

uint8_t oxnb_metric(const oxnb_index_t* handle) {
    return handle ? static_cast<uint8_t>(handle->index.metric()) : 0;
}

}  // extern "C"
