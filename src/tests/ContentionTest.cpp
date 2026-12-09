#include "ContentionTest.hpp"
#include "CpuTimer.hpp"
#include <algorithm>
#include <cuda_check.cuh>
#include <cuda_runtime.h>
#include <iostream>
#include <random>

uint32_t ContentionTest::pickKey(std::mt19937 &gen, const Config &cfg) {
    static thread_local std::uniform_int_distribution<int> pct(0, 99);
    uint32_t key_max = static_cast<uint32_t>(cfg.capacity * 4);
    uint32_t hot = std::max<uint32_t>(1, std::min(cfg.hotKeys, key_max));

    if (pct(gen) < cfg.hotOpPercent) {
        std::uniform_int_distribution<uint32_t> d(1, hot); // hot set
        return d(gen);
    }
    if (hot >= key_max) return 1;
    std::uniform_int_distribution<uint32_t> d(hot + 1, key_max); // cold set
    return d(gen);
}

void ContentionTest::setup(const Config &cfg) {
    std::mt19937 gen(84);
    std::uniform_int_distribution<int> op_dist(0, 99);
    uint32_t key_max = static_cast<uint32_t>(cfg.capacity * 4);
    uint32_t hot = std::max<uint32_t>(1, std::min(cfg.hotKeys, key_max));
    std::uniform_int_distribution<uint32_t> cold_dist(
        hot + 1, std::max(hot + 1, key_max));

    valid_values_.clear();

    // Prefill: always contains the hot keys so lookups/deletes/updates hit
    // real entries, then fill with cold keys up to the load factor.
    size_t prefill_count = static_cast<size_t>(cfg.capacity * cfg.loadFactor);
    prefill_count = std::max<size_t>(prefill_count, hot);
    prefill_.resize(prefill_count);
    for (size_t i = 0; i < prefill_count; ++i) {
        uint32_t key =
            (i < hot) ? static_cast<uint32_t>(i + 1) : cold_dist(gen);
        uint32_t val = static_cast<uint32_t>(i + 1);
        prefill_[i] = {OpsType::INSERT, key, val};
        valid_values_[key].insert(val);
    }

    ops_.resize(cfg.numOps);
    std::unordered_map<uint32_t, size_t> freq;
    for (size_t i = 0; i < cfg.numOps; ++i) {
        int r = op_dist(gen);
        OpsType t = OpsType::LOOKUP;
        if (r < cfg.deletePercent)
            t = OpsType::Delete;
        else if (r < cfg.deletePercent + cfg.insertPercent)
            t = OpsType::INSERT;

        uint32_t key = pickKey(gen, cfg);
        uint32_t val = static_cast<uint32_t>(prefill_count + i + 1);
        ops_[i] = {t, key, val};

        if (t == OpsType::INSERT) valid_values_[key].insert(val);
        ++freq[key];
    }

    size_t max_freq = 0;
    for (auto &kv : freq)
        max_freq = std::max(max_freq, kv.second);
    hot_ratio_ = static_cast<double>(max_freq) / cfg.numOps;
    // std::cout << "[ContentionTest] hotKeys=" << hot
    //           << " hotOpPercent=" << cfg.hotOpPercent
    //           << " hottest key share=" << hot_ratio_ * 100 << "%\n";

    results.assign(cfg.numOps, 0);
}

Metrics ContentionTest::run(HashTable &table, const Config &cfg) {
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

// Under contention the exact interleaving is nondeterministic, so we can't
// compare against a sequential reference. Instead check an invariant: every
// lookup must return 0 (miss/deleted) or a value that was actually inserted
// for that key at some point. Catches torn writes, lost/garbage values, and
// cross-key corruption caused by races.
bool ContentionTest::verify(HashTable &) {
    size_t bad = 0;
    for (size_t i = 0; i < ops_.size(); ++i) {
        if (ops_[i].type != OpsType::LOOKUP) continue;
        uint32_t r = results[i];
        if (r == 0 || r == NOT_FOUND_VAL) continue;
        auto it = valid_values_.find(ops_[i].key);
        if (it == valid_values_.end() || !it->second.count(r)) {
            if (bad++ < 10)
                std::cerr << "[verify] op " << i << " key=" << ops_[i].key
                          << " returned impossible value " << r << "\n";
        }
    }
    if (bad) std::cerr << "[verify] " << bad << " invalid lookups\n";
    return bad == 0;
}

void ContentionTest::end() {
    if (d_ops_) {
        cudaFree(d_ops_);
        d_ops_ = nullptr;
    }
    if (d_results_) {
        cudaFree(d_results_);
        d_results_ = nullptr;
    }
}