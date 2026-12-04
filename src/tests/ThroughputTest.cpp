#include "ThroughputTest.hpp"
#include "CpuTimer.hpp"
#include <cuda_runtime.h>
#include <iostream>
#include <random>

void ThroughputTest::setup(const Config &cfg) {
    std::mt19937 gen(84);
    std::uniform_int_distribution<uint32_t> keys(
        1, static_cast<uint32_t>(cfg.capacity * 2));
    std::uniform_int_distribution<uint32_t> ops(0, 99);

    size_t prefill_count = static_cast<size_t>(cfg.capacity * cfg.loadFactor);
    prefill_.resize(prefill_count);
    for (size_t i = 0; i < prefill_count; i++)
        prefill_.at(i) = {OpType::INSERT, keys(gen), static_cast<uint32_t>(i)};

    ops_.resize(cfg.numOps);
    for (size_t i = 0; i < cfg.numOps; i++) {
        int t = ops(gen);
        OpType o;
        if (t < cfg.deletePercent)
            o = OpType::DELETE;
        else if (t < (cfg.deletePercent + cfg.insertPercent))
            o = OpType::INSERT;
        else
            o = OpType::LOOKUP;

        ops_.at(i) = {o, keys(gen), static_cast<uint32_t>(i)};
    }

    results.resize(cfg.numOps, 0);
    reference = std::make_unique<class CpuRef>(cfg.capacity);
}

Metrics ThroughputTest::run(HashTable &table, const Config &cfg) {
    Metrics metrics;
    table.clear();

    if (table.on_device()) {
        throw std::invalid_argument(std::string("test not implemented yet: "));
    } else {
        // std::vector<uint32_t> dummyPrefill(prefill_.size());
        // Metrics dummyMetrics;
        // table.execute(prefill_.data(), dummyPrefill.data(), prefill_.size(),
        //               dummyMetrics);

        CpuTimer timer;
        timer.start();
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
    std::vector<uint32_t> prefill_res(prefill_.size());
    std::vector<uint32_t> ref_results(ops_.size());

    // if (!prefill_.empty())
    //     reference->execute(prefill_.data(), prefill_res.data(),
    //     prefill_.size(),
    //                        dummy);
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
