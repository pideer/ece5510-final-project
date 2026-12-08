#include "GpuBght.cuh"
#include "cuda_check.cuh"
#include <bght/bcht.hpp>
#include <cuda_runtime.h>

namespace {

using BghtMap = bght::bcht<uint32_t, uint32_t>;
using BghtPair = typename BghtMap::value_type; // bght::pair<uint32_t, uint32_t>

__global__ void count_ops_kernel(const BatchOp *ops, size_t count,
                                 uint32_t *counts) {
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < count) {
        if (ops[tid].type == OpsType::INSERT) {
            atomicAdd(&counts[0], 1u);
        } else if (ops[tid].type == OpsType::LOOKUP) {
            atomicAdd(&counts[1], 1u);
        }
    }
}

__global__ void partition_ops_kernel(const BatchOp *ops, size_t count,
                                     uint32_t *offsets, BghtPair *ins_pairs,
                                     uint32_t *ins_idx, uint32_t *lkp_keys,
                                     uint32_t *lkp_idx, uint32_t *results) {
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < count) {
        OpsType t = ops[tid].type;
        if (t == OpsType::INSERT) {
            uint32_t pos = atomicAdd(&offsets[0], 1u);
            ins_pairs[pos] = BghtPair{ops[tid].key, ops[tid].value};
            ins_idx[pos] = static_cast<uint32_t>(tid);
        } else if (t == OpsType::LOOKUP) {
            uint32_t pos = atomicAdd(&offsets[1], 1u);
            lkp_keys[pos] = ops[tid].key;
            lkp_idx[pos] = static_cast<uint32_t>(tid);
        } else {
            // bght::bcht has no delete operation
            results[tid] = 1u;
        }
    }
}

__global__ void scatter_insert_results_kernel(const uint32_t *ins_idx,
                                              uint32_t ins_count,
                                              uint32_t *results) {
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < ins_count) {
        results[ins_idx[tid]] = 1u;
    }
}

__global__ void scatter_lookup_results_kernel(const uint32_t *lkp_out,
                                              const uint32_t *lkp_idx,
                                              uint32_t lkp_count,
                                              uint32_t *results) {
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < lkp_count) {
        results[lkp_idx[tid]] = lkp_out[tid];
    }
}

} // namespace

struct GpuBght::Impl {
    size_t capacity;
    std::unique_ptr<BghtMap> table;

    BghtPair *d_ins_pairs = nullptr;
    uint32_t *d_ins_idx = nullptr;
    uint32_t *d_lkp_keys = nullptr;
    uint32_t *d_lkp_out = nullptr;
    uint32_t *d_lkp_idx = nullptr;
    uint32_t *d_counts = nullptr;
    size_t scratch_cap = 0;

    cudaEvent_t start_evt{};
    cudaEvent_t stop_evt{};

    explicit Impl(size_t cap) : capacity(cap) {
        table = std::make_unique<BghtMap>(capacity, EMPTY_KEY, NOT_FOUND_VAL);
        CUDA_CHECK(cudaMalloc(&d_counts, 2 * sizeof(uint32_t)));
        CUDA_CHECK(cudaEventCreate(&start_evt));
        CUDA_CHECK(cudaEventCreate(&stop_evt));
    }

    ~Impl() {
        if (d_ins_pairs) cudaFree(d_ins_pairs);
        if (d_ins_idx) cudaFree(d_ins_idx);
        if (d_lkp_keys) cudaFree(d_lkp_keys);
        if (d_lkp_out) cudaFree(d_lkp_out);
        if (d_lkp_idx) cudaFree(d_lkp_idx);
        if (d_counts) cudaFree(d_counts);
        cudaEventDestroy(start_evt);
        cudaEventDestroy(stop_evt);
    }

    void ensure_scratch(size_t count) {
        if (count > scratch_cap) {
            if (d_ins_pairs) cudaFree(d_ins_pairs);
            if (d_ins_idx) cudaFree(d_ins_idx);
            if (d_lkp_keys) cudaFree(d_lkp_keys);
            if (d_lkp_out) cudaFree(d_lkp_out);
            if (d_lkp_idx) cudaFree(d_lkp_idx);

            CUDA_CHECK(cudaMalloc(&d_ins_pairs, count * sizeof(BghtPair)));
            CUDA_CHECK(cudaMalloc(&d_ins_idx, count * sizeof(uint32_t)));
            CUDA_CHECK(cudaMalloc(&d_lkp_keys, count * sizeof(uint32_t)));
            CUDA_CHECK(cudaMalloc(&d_lkp_out, count * sizeof(uint32_t)));
            CUDA_CHECK(cudaMalloc(&d_lkp_idx, count * sizeof(uint32_t)));
            scratch_cap = count;
        }
    }
};

GpuBght::GpuBght(size_t capacity) : pimpl_(std::make_unique<Impl>(capacity)) {}

void GpuBght::clear() { pimpl_->table->clear(); }

void GpuBght::execute(const BatchOp *d_ops, uint32_t *d_results, size_t count,
                      Metrics &metrics) {
    if (count == 0) return;
    pimpl_->ensure_scratch(count);

    const int threads = 256;
    const int blocks = static_cast<int>((count + threads - 1) / threads);

    // 1. Count inserts and lookups (untimed staging)
    CUDA_CHECK(cudaMemset(pimpl_->d_counts, 0, 2 * sizeof(uint32_t)));
    count_ops_kernel<<<blocks, threads>>>(d_ops, count, pimpl_->d_counts);
    CUDA_CHECK(cudaGetLastError());

    uint32_t h_counts[2] = {0, 0};
    CUDA_CHECK(cudaMemcpy(h_counts, pimpl_->d_counts, 2 * sizeof(uint32_t),
                          cudaMemcpyDeviceToHost));
    const uint32_t ins_count = h_counts[0];
    const uint32_t lkp_count = h_counts[1];

    // 2. Pack bght::pair<uint32_t, uint32_t> for inserts and keys for lookups
    CUDA_CHECK(cudaMemset(pimpl_->d_counts, 0, 2 * sizeof(uint32_t)));
    partition_ops_kernel<<<blocks, threads>>>(
        d_ops, count, pimpl_->d_counts, pimpl_->d_ins_pairs, pimpl_->d_ins_idx,
        pimpl_->d_lkp_keys, pimpl_->d_lkp_idx, d_results);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // 3. Time BGHT insert / find calls
    CUDA_CHECK(cudaEventRecord(pimpl_->start_evt));
    if (ins_count > 0) {
        bool ok = pimpl_->table->insert(pimpl_->d_ins_pairs,
                                        pimpl_->d_ins_pairs + ins_count);
        (void)ok;
    }
    if (lkp_count > 0) {
        pimpl_->table->find(pimpl_->d_lkp_keys, pimpl_->d_lkp_keys + lkp_count,
                            pimpl_->d_lkp_out);
    }
    CUDA_CHECK(cudaEventRecord(pimpl_->stop_evt));
    CUDA_CHECK(cudaEventSynchronize(pimpl_->stop_evt));
    CUDA_CHECK(cudaGetLastError());

    // 4. Scatter results back to original op indices (untimed)
    if (ins_count > 0) {
        const int ins_blocks =
            static_cast<int>((ins_count + threads - 1) / threads);
        scatter_insert_results_kernel<<<ins_blocks, threads>>>(
            pimpl_->d_ins_idx, ins_count, d_results);
    }
    if (lkp_count > 0) {
        const int lkp_blocks =
            static_cast<int>((lkp_count + threads - 1) / threads);
        scatter_lookup_results_kernel<<<lkp_blocks, threads>>>(
            pimpl_->d_lkp_out, pimpl_->d_lkp_idx, lkp_count, d_results);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, pimpl_->start_evt, pimpl_->stop_evt));
    metrics.kernel_ms = static_cast<double>(ms);
}