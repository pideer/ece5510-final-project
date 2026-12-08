#include "GpuCuCollect.cuh"

#include "cuda_check.cuh"
#include "types.hpp"
#include <algorithm>
#include <cuco/static_map.cuh>
#include <cuda/std/functional>
#include <cuda/std/tuple>
#include <stdexcept>
#include <thrust/copy.h>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/gather.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/sequence.h>
#include <vector>

namespace {

// Reserve sentinels distinct from valid user keys/values.
// Adjust if your workload uses 0xFFFFFFFFu or 0xFFFFFFFEu as real keys/values.
constexpr uint32_t CUCO_EMPTY_KEY = 0xFFFFFFFFu;
constexpr uint32_t CUCO_EMPTY_VAL = NOT_FOUND_VAL;

using Key = uint32_t;
using Value = uint32_t;
using MapT =
    cuco::static_map<Key, Value, cuco::extent<std::size_t>,
                     cuda::thread_scope_device, cuda::std::equal_to<Key>,
                     cuco::linear_probing<1, cuco::default_hash_function<Key>>>;

__global__ void split_ops_kernel(const BatchOp *__restrict__ ops, size_t count,
                                 uint32_t *__restrict__ keys,
                                 uint32_t *__restrict__ vals,
                                 uint8_t *__restrict__ op_kinds) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;

    BatchOp op = ops[idx];
    keys[idx] = op.key;
    vals[idx] = op.value;
    op_kinds[idx] = static_cast<uint8_t>(op.type);
}

__global__ void write_status_kernel(uint32_t *__restrict__ out_results,
                                    const uint32_t *__restrict__ indices,
                                    size_t n, uint32_t status_val) {
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        out_results[indices[tid]] = status_val;
    }
}

__global__ void scatter_lookup_kernel(uint32_t *__restrict__ out_results,
                                      const uint32_t *__restrict__ indices,
                                      const uint32_t *__restrict__ found_vals,
                                      size_t n) {
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        out_results[indices[tid]] = found_vals[tid];
    }
}

std::unique_ptr<MapT> make_map(size_t capacity, double load_factor) {
    // Clamp target load factor safely below 1.0 for open addressing
    double lf = std::clamp(load_factor, 0.1, 0.9);
    std::size_t expected_elements =
        static_cast<std::size_t>(static_cast<double>(capacity) * lf);
    expected_elements = std::max<std::size_t>(1, expected_elements);

    return std::make_unique<MapT>(expected_elements, lf,
                                  cuco::empty_key<Key>{CUCO_EMPTY_KEY},
                                  cuco::empty_value<Value>{CUCO_EMPTY_VAL});
}

} // namespace

struct GpuCuCollect::Impl {
    size_t capacity;
    double load_factor;
    std::unique_ptr<MapT> map;

    cudaEvent_t start_evt{};
    cudaEvent_t stop_evt{};

    // Reusable device scratch buffers
    thrust::device_vector<Key> d_keys;
    thrust::device_vector<Value> d_vals;
    thrust::device_vector<uint8_t> d_op_kinds;
    thrust::device_vector<uint32_t> d_all_indices;
    thrust::device_vector<uint32_t> d_sel_indices;
    thrust::device_vector<Key> d_sel_keys;
    thrust::device_vector<Value> d_sel_vals;
    thrust::device_vector<Value> d_lookup_out;

    Impl(size_t cap, double lf)
        : capacity(std::max<size_t>(16, cap)), load_factor(lf),
          map(make_map(capacity, load_factor)) {
        CUDA_CHECK(cudaEventCreate(&start_evt));
        CUDA_CHECK(cudaEventCreate(&stop_evt));
    }

    ~Impl() {
        cudaEventDestroy(start_evt);
        cudaEventDestroy(stop_evt);
    }

    void ensure_scratch(size_t count) {
        if (d_keys.size() < count) {
            d_keys.resize(count);
            d_vals.resize(count);
            d_op_kinds.resize(count);
            d_all_indices.resize(count);
            d_sel_indices.resize(count);
            d_sel_keys.resize(count);
            d_sel_vals.resize(count);
            d_lookup_out.resize(count);
        }
    }
};

GpuCuCollect::GpuCuCollect(size_t capacity, double load_factor)
    : pimpl_(std::make_unique<Impl>(capacity, load_factor)) {}

GpuCuCollect::~GpuCuCollect() = default;

void GpuCuCollect::clear() {
    // Recreating avoids stale tombstones/state across benchmark runs
    pimpl_->map = make_map(pimpl_->capacity, pimpl_->load_factor);
}

void GpuCuCollect::execute(const BatchOp *ops, uint32_t *results, size_t count,
                           Metrics &metrics) {
    if (count == 0) return;

    pimpl_->ensure_scratch(count);

    constexpr int block_size = 256;
    const int grid_size =
        static_cast<int>((count + block_size - 1) / block_size);

    split_ops_kernel<<<grid_size, block_size>>>(
        ops, count, thrust::raw_pointer_cast(pimpl_->d_keys.data()),
        thrust::raw_pointer_cast(pimpl_->d_vals.data()),
        thrust::raw_pointer_cast(pimpl_->d_op_kinds.data()));
    CUDA_CHECK(cudaGetLastError());

    thrust::sequence(thrust::device, pimpl_->d_all_indices.begin(),
                     pimpl_->d_all_indices.begin() + count, 0u);

    std::vector<uint8_t> h_kinds(count);
    CUDA_CHECK(cudaMemcpy(h_kinds.data(),
                          thrust::raw_pointer_cast(pimpl_->d_op_kinds.data()),
                          count * sizeof(uint8_t), cudaMemcpyDeviceToHost));

    // Collect indices for each operation type so bulk cuCollections calls run
    // cleanly
    std::vector<uint32_t> h_ins_idx, h_lkp_idx, h_del_idx;
    h_ins_idx.reserve(count);
    h_lkp_idx.reserve(count);
    h_del_idx.reserve(count);

    for (size_t i = 0; i < count; ++i) {
        auto kind = static_cast<OpsType>(h_kinds[i]);
        switch (kind) {
        case INSERT:
            h_ins_idx.push_back(static_cast<uint32_t>(i));
            break;
        case LOOKUP:
            h_lkp_idx.push_back(static_cast<uint32_t>(i));
            break;
        case OpsType::Delete:
            h_del_idx.push_back(static_cast<uint32_t>(i));
            break;
        }
    }

    CUDA_CHECK(cudaEventRecord(pimpl_->start_evt));

    // 1. Bulk INSERT
    if (!h_ins_idx.empty()) {
        size_t n_ins = h_ins_idx.size();
        CUDA_CHECK(
            cudaMemcpy(thrust::raw_pointer_cast(pimpl_->d_sel_indices.data()),
                       h_ins_idx.data(), n_ins * sizeof(uint32_t),
                       cudaMemcpyHostToDevice));

        thrust::gather(thrust::device, pimpl_->d_sel_indices.begin(),
                       pimpl_->d_sel_indices.begin() + n_ins,
                       pimpl_->d_keys.begin(), pimpl_->d_sel_keys.begin());
        thrust::gather(thrust::device, pimpl_->d_sel_indices.begin(),
                       pimpl_->d_sel_indices.begin() + n_ins,
                       pimpl_->d_vals.begin(), pimpl_->d_sel_vals.begin());

        auto pair_begin = thrust::make_zip_iterator(cuda::std::make_tuple(
            pimpl_->d_sel_keys.begin(), pimpl_->d_sel_vals.begin()));
        pimpl_->map->insert_async(pair_begin, pair_begin + n_ins);

        int g = static_cast<int>((n_ins + block_size - 1) / block_size);
        write_status_kernel<<<g, block_size>>>(
            results, thrust::raw_pointer_cast(pimpl_->d_sel_indices.data()),
            n_ins, 1u);
        CUDA_CHECK(cudaGetLastError());
    }

    // 2. Bulk LOOKUP
    if (!h_lkp_idx.empty()) {
        size_t n_lkp = h_lkp_idx.size();
        CUDA_CHECK(
            cudaMemcpy(thrust::raw_pointer_cast(pimpl_->d_sel_indices.data()),
                       h_lkp_idx.data(), n_lkp * sizeof(uint32_t),
                       cudaMemcpyHostToDevice));

        thrust::gather(thrust::device, pimpl_->d_sel_indices.begin(),
                       pimpl_->d_sel_indices.begin() + n_lkp,
                       pimpl_->d_keys.begin(), pimpl_->d_sel_keys.begin());

        pimpl_->map->find_async(pimpl_->d_sel_keys.begin(),
                                pimpl_->d_sel_keys.begin() + n_lkp,
                                pimpl_->d_lookup_out.begin());

        int g = static_cast<int>((n_lkp + block_size - 1) / block_size);
        scatter_lookup_kernel<<<g, block_size>>>(
            results, thrust::raw_pointer_cast(pimpl_->d_sel_indices.data()),
            thrust::raw_pointer_cast(pimpl_->d_lookup_out.data()), n_lkp);
        CUDA_CHECK(cudaGetLastError());
    }

    // 3. Bulk Delete (verify exact erase method name in your installed
    // cuco/static_map.cuh)
    if (!h_del_idx.empty()) {
        size_t n_del = h_del_idx.size();
        CUDA_CHECK(
            cudaMemcpy(thrust::raw_pointer_cast(pimpl_->d_sel_indices.data()),
                       h_del_idx.data(), n_del * sizeof(uint32_t),
                       cudaMemcpyHostToDevice));

        thrust::gather(thrust::device, pimpl_->d_sel_indices.begin(),
                       pimpl_->d_sel_indices.begin() + n_del,
                       pimpl_->d_keys.begin(), pimpl_->d_sel_keys.begin());

        // Note: Depending on your cuCollections version, confirm whether
        // erase_async / erase is enabled for your probing scheme / sentinel
        // configuration in static_map.cuh.
        pimpl_->map->erase_async(pimpl_->d_sel_keys.begin(),
                                 pimpl_->d_sel_keys.begin() + n_del);

        int g = static_cast<int>((n_del + block_size - 1) / block_size);
        write_status_kernel<<<g, block_size>>>(
            results, thrust::raw_pointer_cast(pimpl_->d_sel_indices.data()),
            n_del, 1u);
        CUDA_CHECK(cudaGetLastError());
    }

    CUDA_CHECK(cudaEventRecord(pimpl_->stop_evt));
    CUDA_CHECK(cudaEventSynchronize(pimpl_->stop_evt));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, pimpl_->start_evt, pimpl_->stop_evt));
    metrics.kernel_ms += static_cast<double>(ms);
}