#pragma once

#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace oxnb::subbitq {

struct FVecsDataset {
    size_t count = 0;
    size_t dim = 0;
    std::vector<float> data;

    const float* row(size_t i) const noexcept { return data.data() + i * dim; }
    float* row(size_t i) noexcept { return data.data() + i * dim; }
};

struct IVecsDataset {
    size_t count = 0;
    size_t k = 0;
    std::vector<int32_t> data;

    const int32_t* row(size_t i) const noexcept { return data.data() + i * k; }
};

inline FVecsDataset load_fvecs(const std::string& path, size_t max_count = 0) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        throw std::runtime_error("load_fvecs: failed to open " + path);
    }
    const std::streamsize file_bytes = in.tellg();
    if (file_bytes < 4) {
        throw std::runtime_error("load_fvecs: file too small: " + path);
    }
    in.seekg(0, std::ios::beg);

    int32_t d = 0;
    in.read(reinterpret_cast<char*>(&d), sizeof(int32_t));
    if (d <= 0) {
        throw std::runtime_error("load_fvecs: invalid dimension in " + path);
    }
    const size_t dim = static_cast<size_t>(d);
    const size_t row_bytes = sizeof(int32_t) + dim * sizeof(float);
    const size_t total_rows = static_cast<size_t>(file_bytes) / row_bytes;
    const size_t n = (max_count > 0 && max_count < total_rows) ? max_count : total_rows;

    FVecsDataset ds;
    ds.count = n;
    ds.dim = dim;
    ds.data.resize(n * dim);

    in.seekg(0, std::ios::beg);
    for (size_t i = 0; i < n; ++i) {
        int32_t rd = 0;
        in.read(reinterpret_cast<char*>(&rd), sizeof(int32_t));
        if (static_cast<size_t>(rd) != dim) {
            throw std::runtime_error("load_fvecs: inconsistent dimension at row " + std::to_string(i));
        }
        in.read(reinterpret_cast<char*>(ds.row(i)), static_cast<std::streamsize>(dim * sizeof(float)));
    }
    return ds;
}

inline IVecsDataset load_ivecs(const std::string& path, size_t max_count = 0) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        throw std::runtime_error("load_ivecs: failed to open " + path);
    }
    const std::streamsize file_bytes = in.tellg();
    if (file_bytes < 4) {
        throw std::runtime_error("load_ivecs: file too small: " + path);
    }
    in.seekg(0, std::ios::beg);

    int32_t k_val = 0;
    in.read(reinterpret_cast<char*>(&k_val), sizeof(int32_t));
    if (k_val <= 0) {
        throw std::runtime_error("load_ivecs: invalid k in " + path);
    }
    const size_t k = static_cast<size_t>(k_val);
    const size_t row_bytes = sizeof(int32_t) + k * sizeof(int32_t);
    const size_t total_rows = static_cast<size_t>(file_bytes) / row_bytes;
    const size_t n = (max_count > 0 && max_count < total_rows) ? max_count : total_rows;

    IVecsDataset ds;
    ds.count = n;
    ds.k = k;
    ds.data.resize(n * k);

    in.seekg(0, std::ios::beg);
    for (size_t i = 0; i < n; ++i) {
        int32_t rk = 0;
        in.read(reinterpret_cast<char*>(&rk), sizeof(int32_t));
        if (static_cast<size_t>(rk) != k) {
            throw std::runtime_error("load_ivecs: inconsistent k at row " + std::to_string(i));
        }
        in.read(reinterpret_cast<char*>(ds.data.data() + i * k), static_cast<std::streamsize>(k * sizeof(int32_t)));
    }
    return ds;
}

}  // namespace oxnb::subbitq
