#include "ThroughputTest.hpp"
#include "CpuTimer.hpp"
#include <cuda_check.cuh>
#include <cuda_runtime.h>
#include <iostream>
#include <numeric>
#include <random>

void ThroughputTest::setup(const Config &cfg) {
    std::mt19937 gen(84);
    uint32_t key_max = static_cast<uint32_t>(cfg.capacity * 4);
    std::uniform_int_distribution<uint32_t> key_dist(1, key_max);
    std::uniform_int_distribution<int> op_dist(0, 99);

    size_t prefill_count = static_cast<size_t>(cfg.capacity * cfg.loadFactor);
    prefill_.resize(prefill_count);
    for (size_t i = 0; i < prefill_count; ++i) {
        prefill_[i] = {OpsType::INSERT, key_dist(gen),
                       static_cast<uint32_t>(i + 1)};
    }

    ops_.resize(cfg.numOps);
    for (size_t i = 0; i < cfg.numOps; ++i) {
        int r = op_dist(gen);
        OpsType t = OpsType::LOOKUP;
        if (r < cfg.deletePercent)
            t = OpsType::Delete;
        else if (r < cfg.deletePercent + cfg.insertPercent)
            t = OpsType::INSERT;
        ops_[i] = {t, key_dist(gen), static_cast<uint32_t>(i + 1)};
    }

    results.assign(cfg.numOps, 0);
}

Metrics ThroughputTest::run(HashTable &table, const Config &cfg) {
    Metrics metrics;
    table.clear();

    if (table.on_device()) {
        if (!prefill_.empty()) {
            BatchOp *d_pre = nullptr;
            uint32_t *d_pre_res = nullptr;
            CUDA_CHECK(cudaMalloc(&d_pre, prefill_.size() * sizeof(BatchOp)));
            CUDA_CHECK(
                cudaMalloc(&d_pre_res, prefill_.size() * sizeof(uint32_t)));
            CUDA_CHECK(cudaMemcpy(d_pre, prefill_.data(),
                                  prefill_.size() * sizeof(BatchOp),
                                  cudaMemcpyHostToDevice));
            Metrics dummy;
            table.execute(d_pre, d_pre_res, prefill_.size(), dummy);
            cudaFree(d_pre);
            cudaFree(d_pre_res);
        }

        CUDA_CHECK(cudaMalloc(&d_ops_, ops_.size() * sizeof(BatchOp)));
        CUDA_CHECK(cudaMalloc(&d_results_, ops_.size() * sizeof(uint32_t)));

        CpuTimer e2e;
        CUDA_CHECK(cudaMemcpy(d_ops_, ops_.data(),
                              ops_.size() * sizeof(BatchOp),
                              cudaMemcpyHostToDevice));
        table.execute(d_ops_, d_results_, ops_.size(), metrics);
        CUDA_CHECK(cudaMemcpy(results.data(), d_results_,
                              ops_.size() * sizeof(uint32_t),
                              cudaMemcpyDeviceToHost));
        metrics.total_ms = e2e.elapsed_ms();
    } else {
        if (!prefill_.empty()) {
            std::vector<uint32_t> pre_res(prefill_.size());
            Metrics dummy;
            table.execute(prefill_.data(), pre_res.data(), prefill_.size(),
                          dummy);
        }

        CpuTimer timer;
        table.execute(ops_.data(), results.data(), ops_.size(), metrics);
        metrics.total_ms = timer.elapsed_ms();
        metrics.kernel_ms = metrics.total_ms;
    }

    metrics.throughput_mops =
        (ops_.size() / 1e6) / (metrics.kernel_ms / 1000.0);
    return metrics;
}

void ThroughputTest::end() {
    if (d_ops_) {
        cudaFree(d_ops_);
        d_ops_ = nullptr;
    }
    if (d_results_) {
        cudaFree(d_results_);
        d_results_ = nullptr;
    }
}
