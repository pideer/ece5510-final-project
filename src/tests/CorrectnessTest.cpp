#include "CorrectnessTest.hpp"

#include "CpuTimer.hpp"
#include "types.hpp"
#include <cuda_check.cuh>
#include <cuda_runtime.h>
#include <iostream>
#include <numeric>
#include <random>

void CorrectnessTest::setup(const Config &cfg) {

    std::mt19937 gen(84);
    size_t n_keys = std::max<size_t>(
        16, std::min<size_t>(cfg.numOps / 4, cfg.capacity / 2));

    std::vector<uint32_t> keys(n_keys);
    std::iota(keys.begin(), keys.end(), 1u);
    std::shuffle(keys.begin(), keys.end(), gen);

    phases_.clear();
    phases_.resize(4);
    phase_results_.resize(4);

    // Phase 1: Deterministic unique-key inserts
    phases_[0].reserve(n_keys);
    for (size_t i = 0; i < n_keys; ++i) {
        phases_[0].push_back(
            {OpsType::INSERT, keys[i], static_cast<uint32_t>(1000u + i)});
    }

    // Phase 2: Lookups on present keys + disjoint missing keys
    size_t missing_count = std::max<size_t>(8, n_keys / 4);
    phases_[1].reserve(n_keys + missing_count);
    for (size_t i = 0; i < n_keys; ++i) {
        phases_[1].push_back({OpsType::LOOKUP, keys[i], 0u});
    }
    for (size_t i = 0; i < missing_count; ++i) {
        phases_[1].push_back(
            {OpsType::LOOKUP, static_cast<uint32_t>(10000000u + i), 0u});
    }

    // Phase 3: Delete even-indexed keys
    phases_[2].reserve((n_keys + 1) / 2);
    for (size_t i = 0; i < n_keys; i += 2) {
        phases_[2].push_back({OpsType::Delete, keys[i], 0u});
    }

    // Phase 4: Verify deleted keys are gone and odd keys remain
    phases_[3].reserve(n_keys);
    for (size_t i = 0; i < n_keys; ++i) {
        phases_[3].push_back({OpsType::LOOKUP, keys[i], 0u});
    }

    max_phase_ops_ = 0;
    for (size_t p = 0; p < phases_.size(); ++p) {
        phase_results_[p].assign(phases_[p].size(), 0u);
        max_phase_ops_ = std::max(max_phase_ops_, phases_[p].size());
    }

    reference_ = std::make_unique<class CpuRef>(cfg.capacity);
}

Metrics CorrectnessTest::run(HashTable &table, const Config &cfg) {
    Metrics metrics;
    table.clear();

    size_t total_ops = 0;
    for (const auto &ph : phases_)
        total_ops += ph.size();

    if (table.on_device()) {
        CUDA_CHECK(cudaMalloc(&d_ops_, max_phase_ops_ * sizeof(BatchOp)));
        CUDA_CHECK(cudaMalloc(&d_results_, max_phase_ops_ * sizeof(uint32_t)));

        CpuTimer e2e;
        for (size_t p = 0; p < phases_.size(); ++p) {
            const size_t n = phases_[p].size();
            if (n == 0) continue;

            Metrics phase_m;
            CUDA_CHECK(cudaMemcpy(d_ops_, phases_[p].data(),
                                  n * sizeof(BatchOp), cudaMemcpyHostToDevice));
            table.execute(d_ops_, d_results_, n, phase_m);
            CUDA_CHECK(cudaMemcpy(phase_results_[p].data(), d_results_,
                                  n * sizeof(uint32_t),
                                  cudaMemcpyDeviceToHost));

            metrics.kernel_ms += phase_m.kernel_ms;
            metrics.total_retries += phase_m.total_retries;
            metrics.avg_probes += phase_m.avg_probes * static_cast<double>(n);
        }
        metrics.total_ms = e2e.elapsed_ms();
    } else {
        CpuTimer timer;
        for (size_t p = 0; p < phases_.size(); ++p) {
            const size_t n = phases_[p].size();
            if (n == 0) continue;

            Metrics phase_m;
            table.execute(phases_[p].data(), phase_results_[p].data(), n,
                          phase_m);
            metrics.total_retries += phase_m.total_retries;
            metrics.avg_probes += phase_m.avg_probes * static_cast<double>(n);
        }
        metrics.total_ms = timer.elapsed_ms();
        metrics.kernel_ms = metrics.total_ms;
    }

    if (total_ops > 0) {
        metrics.avg_probes /= static_cast<double>(total_ops);
        metrics.throughput_mops = (static_cast<double>(total_ops) / 1e6) /
                                  (metrics.kernel_ms / 1000.0);
    }
    return metrics;
}

bool CorrectnessTest::verify(HashTable &table) {
    reference_->clear();
    Metrics dummy;

    for (size_t p = 0; p < phases_.size(); ++p) {
        const size_t n = phases_[p].size();
        if (n == 0) continue;

        std::vector<uint32_t> ref_res(n, 0u);
        reference_->execute(phases_[p].data(), ref_res.data(), n, dummy);

        for (size_t i = 0; i < n; ++i) {
            if (phase_results_[p][i] != ref_res[i]) {
                std::cerr << "[VERIFY FAIL] phase=" << p << " idx=" << i
                          << " op=" << static_cast<uint32_t>(phases_[p][i].type)
                          << " key=" << phases_[p][i].key
                          << " got=" << phase_results_[p][i]
                          << " expected=" << ref_res[i] << "\n";
                return false;
            }
        }
    }
    return true;
}

void CorrectnessTest::end() {
    if (d_ops_) {
        cudaFree(d_ops_);
        d_ops_ = nullptr;
    }
    if (d_results_) {
        cudaFree(d_results_);
        d_results_ = nullptr;
    }
}
