#include "ThroughputTest.hpp"
#include "CpuTimer.hpp"
#include <cuda_check.cuh>
#include <cuda_runtime.h>
#include <iostream>
#include <numeric>
#include <random>

void ThroughputTest::setup(const Config &cfg) {
    std::mt19937 gen(84);
    std::uniform_int_distribution<uint32_t> keys(
        1, static_cast<uint32_t>(cfg.capacity * 2));
    std::uniform_int_distribution<uint32_t> ops(0, 99);

    size_t prefill_count = static_cast<size_t>(cfg.capacity * cfg.loadFactor);
    prefill_.resize(prefill_count);
    ops_.resize(cfg.numOps);

    uint32_t total_needed = static_cast<uint32_t>(prefill_count + cfg.numOps);
    std::vector<uint32_t> key_pool(std::max<uint32_t>(
        total_needed, static_cast<uint32_t>(cfg.capacity * 2)));
    std::iota(key_pool.begin(), key_pool.end(), 1u);
    std::shuffle(key_pool.begin(), key_pool.end(), gen);

    for (size_t i = 0; i < prefill_count; i++)
        prefill_.at(i) = {OpType::INSERT, key_pool[i],
                          static_cast<uint32_t>(i)};

    for (size_t i = 0; i < cfg.numOps; i++) {
        int t = ops(gen);
        OpType o;
        if (t < cfg.deletePercent)
            o = OpType::DELETE;
        else if (t < (cfg.deletePercent + cfg.insertPercent))
            o = OpType::INSERT;
        else
            o = OpType::LOOKUP;

        uint32_t k;
        if (o == OpType::INSERT || prefill_count == 0)
            k = key_pool[prefill_count + i];
        else
            k = key_pool[i % prefill_count];
        ops_.at(i) = {o, k, static_cast<uint32_t>(i)};
    }

    results.resize(cfg.numOps, 0);
    reference = std::make_unique<class CpuRef>(cfg.capacity);
}

Metrics ThroughputTest::run(HashTable &table, const Config &cfg) {
    Metrics metrics;
    table.clear();

    if (table.on_device()) {
        max_buf_elems_ = std::max(prefill_.size(), ops_.size());
        CUDA_CHECK(cudaMalloc(&d_ops_, max_buf_elems_ * sizeof(BatchOp)));
        CUDA_CHECK(cudaMalloc(&d_results_, max_buf_elems_ * sizeof(uint32_t)));

        // prefill table to target load factor
        if (!prefill_.empty()) {
            CUDA_CHECK(cudaMemcpy(d_ops_, prefill_.data(),
                                  prefill_.size() * sizeof(BatchOp),
                                  cudaMemcpyHostToDevice));
            Metrics dummy;
            table.execute(d_ops_, d_results_, prefill_.size(), dummy);
        }

        // timed benchmark
        CpuTimer e2e;
        e2e.start();
        CUDA_CHECK(cudaMemcpy(d_ops_, ops_.data(),
                              ops_.size() * sizeof(BatchOp),
                              cudaMemcpyHostToDevice));
        table.execute(d_ops_, d_results_, ops_.size(), metrics);
        CUDA_CHECK(cudaMemcpy(results.data(), d_results_,
                              ops_.size() * sizeof(uint32_t),
                              cudaMemcpyDeviceToHost));
        metrics.total_ms = e2e.elapsed_ms();
    } else {
        std::vector<uint32_t> dummyPrefill(prefill_.size());
        Metrics dummyMetrics;
        table.execute(prefill_.data(), dummyPrefill.data(), prefill_.size(),
                      dummyMetrics);

        CpuTimer timer;
        table.execute(ops_.data(), results.data(), ops_.size(), metrics);
        metrics.total_ms = timer.elapsed_ms();
        metrics.kernel_ms = metrics.total_ms;
    }

    metrics.throughput_mops =
        (ops_.size() / 1e6) / (metrics.kernel_ms / 1000.0);
    return metrics;
}

bool ThroughputTest::verify(HashTable &table) {
    Metrics dummy;
    std::vector<uint32_t> prefill_results(prefill_.size());
    std::vector<uint32_t> ref_results(ops_.size());

    reference->execute(prefill_.data(), prefill_results.data(), prefill_.size(),
                       dummy);
    reference->execute(ops_.data(), ref_results.data(), ops_.size(), dummy);

    for (size_t i = 0; i < ops_.size(); ++i) {
        if (results[i] != ref_results[i]) {
            std::cerr << "[VERIFY FAIL] idx=" << i << " key=" << ops_[i].key
                      << " got=" << results[i] << " expected=" << ref_results[i]
                      << "\n";
            return false;
        }
    }
    return true;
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
