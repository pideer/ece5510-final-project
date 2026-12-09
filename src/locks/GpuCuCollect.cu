// GpuCuCollect.cu
#include "GpuCuCollect.cuh"
#include "cuda_check.cuh"
#include "types.hpp"

#include <algorithm>
#include <cmath>
#include <cooperative_groups.h>
#include <cuco/static_map.cuh>
#include <cuda/std/functional>
#include <memory>
#include <stdexcept>

namespace cg = cooperative_groups;

namespace {

using Key = uint32_t;
using Value = uint32_t;
constexpr int CGSize = 4;
using Probe = cuco::linear_probing<CGSize, cuco::default_hash_function<Key>>;
using ExtentT = cuco::extent<std::size_t>;
using MapT = cuco::static_map<Key, Value, ExtentT, cuda::thread_scope_device,
                              cuda::std::equal_to<Key>, Probe>;

// Result convention:
//   INSERT -> 1 if newly inserted, 0 if duplicate or table full
//   LOOKUP -> stored value, or NOT_FOUND_VAL
//   Delete -> 1 if erased, 0 if missing
template <int TileSize, class Ref>
__global__ void batch_kernel(Ref ref, const BatchOp *d_ops, uint32_t *d_results,
                             size_t n) {
    const auto block = cg::this_thread_block();
    const auto tile = cg::tiled_partition<TileSize>(block);

    const size_t op_idx =
        (blockIdx.x * size_t(blockDim.x) + threadIdx.x) / TileSize;
    if (op_idx >= n) return;

    const BatchOp op = d_ops[op_idx];
    uint32_t r = 0;

    switch (op.type) {
    case INSERT: {
        const bool inserted =
            ref.insert(tile, cuco::pair<Key, Value>{op.key, op.value});
        if (tile.thread_rank() == 0) {
            r = inserted ? 1u : 0u;
        }
        break;
    }
    case LOOKUP: {
        const auto it = ref.find(tile, op.key);
        if (tile.thread_rank() == 0) {
            r = (it == ref.end()) ? NOT_FOUND_VAL : it->second;
        }
        break;
    }
    case Delete: {
        const bool erased = ref.erase(tile, op.key);
        if (tile.thread_rank() == 0) {
            r = erased ? 1u : 0u;
        }
        break;
    }
    default:
        if (tile.thread_rank() == 0) {
            r = 0u;
        }
        break;
    }

    if (tile.thread_rank() == 0) {
        d_results[op_idx] = r;
    }
}

size_t compute_map_slots(size_t capacity, double load_factor) {
    const size_t base = std::max<size_t>(64, capacity);
    if (!(load_factor > 0.0) || !(load_factor < 1.0)) {
        return std::max<size_t>(
            64, static_cast<size_t>(std::ceil(double(base) / 0.75)));
    }
    const double clamped_lf = std::clamp(load_factor, 0.1, 0.85);
    return std::max<size_t>(
        64, static_cast<size_t>(std::ceil(double(base) / clamped_lf)));
}

} // namespace

struct GpuCuCollect::Impl {
    MapT map;
    cudaEvent_t t0{}, t1{};

    explicit Impl(size_t slots)
        : map(ExtentT{slots}, cuco::empty_key<Key>{EMPTY_KEY},
              cuco::empty_value<Value>{NOT_FOUND_VAL},
              cuco::erased_key<Key>{TOMBSTONE_KEY}, cuda::std::equal_to<Key>{},
              Probe{}) {
        CUDA_CHECK(cudaEventCreate(&t0));
        CUDA_CHECK(cudaEventCreate(&t1));
    }

    ~Impl() {
        cudaEventDestroy(t0);
        cudaEventDestroy(t1);
    }
};

GpuCuCollect::GpuCuCollect(size_t capacity, double load_factor)
    : pimpl_(std::make_unique<Impl>(compute_map_slots(capacity, load_factor))) {
}

void GpuCuCollect::clear() {
    pimpl_->map.clear();
    CUDA_CHECK(cudaDeviceSynchronize());
}

void GpuCuCollect::execute(const BatchOp *ops, uint32_t *results, size_t count,
                           Metrics &metrics) {
    if (count == 0) return;
    if (ops == nullptr || results == nullptr) {
        throw std::invalid_argument(
            "GpuCuCollect::execute: null device ops or results pointer");
    }

    auto &d = *pimpl_;
    auto ref = d.map.ref(cuco::insert, cuco::find, cuco::erase);

    constexpr int block = 256;
    const size_t total_threads = count * size_t(CGSize);
    const int grid = static_cast<int>((total_threads + block - 1) / block);

    CUDA_CHECK(cudaEventRecord(d.t0));
    batch_kernel<CGSize><<<grid, block>>>(ref, ops, results, count);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(d.t1));
    CUDA_CHECK(cudaEventSynchronize(d.t1));

    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, d.t0, d.t1));
    metrics.kernel_ms += ms;
}