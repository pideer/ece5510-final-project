#include "GpuSlabLock.cuh"
#include <cuda_check.cuh>
#include <cuda_runtime.h>

namespace {
constexpr uint32_t NULL_SLAB = 0xFFFFFFFFu;
constexpr uint32_t SLAB_WORDS = 32; // 1 warp = 32 lanes
constexpr uint32_t SLOTS_PER_SLAB = 31;

__device__ __forceinline__ uint64_t pack_kv(uint32_t k, uint32_t v) {
    return (static_cast<uint64_t>(k) << 32) | static_cast<uint64_t>(v);
}
__device__ __forceinline__ uint32_t unpack_key(uint64_t kv) {
    return static_cast<uint32_t>(kv >> 32);
}
__device__ __forceinline__ uint32_t unpack_val(uint64_t kv) {
    return static_cast<uint32_t>(kv & 0xFFFFFFFFu);
}

__device__ __forceinline__ uint32_t hash_bucket(uint32_t k,
                                                uint32_t num_buckets) {
    k ^= k >> 16;
    k *= 0x85ebca6bu;
    k ^= k >> 13;
    k *= 0xc2b2ae35u;
    k ^= k >> 16;
    return k % num_buckets;
}

__device__ __forceinline__ void warp_lock_bucket(int *bucket_locks,
                                                 uint32_t bucket, int lane,
                                                 size_t *d_retries) {
    if (lane == 0) {
        size_t spins = 0;
        while (atomicCAS(&bucket_locks[bucket], 0, 1) != 0) {
            ++spins;
        }
        if (spins > 0) atomicAdd(d_retries, spins);
        __threadfence(); // Ensure prior lock holder's global writes are visible
    }
    __syncwarp();
}

__device__ __forceinline__ void warp_unlock_bucket(int *bucket_locks,
                                                   uint32_t bucket, int lane) {
    __syncwarp();
    if (lane == 0) {
        __threadfence(); // Flush all slab writes before releasing lock
        atomicExch(&bucket_locks[bucket], 0);
    }
}

__device__ __forceinline__ void record_slab_probe(size_t *d_probes, int lane) {
    if (lane == 0 && d_probes != nullptr) {
        atomicAdd(d_probes, 1ULL);
    }
}

struct DeviceSlabTable {
    uint64_t *slabs;        // [max_slabs * 32]
    uint32_t *bucket_heads; // [num_buckets] -> head slab index
    int *bucket_locks;      // [num_buckets] -> 0 = unlocked, 1 = locked
    uint32_t *pool_bump;    // Atomic bump allocator for new slabs
    size_t *retries;
    size_t *probes;
    uint32_t num_buckets;
    uint32_t max_slabs;
};

__global__ void slab_batch_kernel(DeviceSlabTable tbl, const BatchOp *ops,
                                  uint32_t *results, size_t count) {
    const uint32_t global_tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t warp_id = global_tid / 32;
    const int lane = threadIdx.x & 31;
    const uint32_t total_warps = (gridDim.x * blockDim.x) / 32;

    const uint64_t empty_word = pack_kv(EMPTY_KEY, NOT_FOUND_VAL);

    // Grid-stride loop where each warp cooperatively processes 1 operation at a
    // time
    for (size_t op_idx = warp_id; op_idx < count; op_idx += total_warps) {
        BatchOp op = ops[op_idx];
        uint32_t bucket = hash_bucket(op.key, tbl.num_buckets);

        // Acquire per-bucket spin lock via lane 0
        warp_lock_bucket(tbl.bucket_locks, bucket, lane, tbl.retries);

        uint32_t curr_slab = tbl.bucket_heads[bucket];
        uint32_t out_res = (op.type == OpsType::LOOKUP) ? NOT_FOUND_VAL : 0u;

        if (op.type == OpsType::LOOKUP) {
            while (curr_slab != NULL_SLAB) {
                record_slab_probe(tbl.probes, lane);
                uint64_t word = tbl.slabs[curr_slab * SLAB_WORDS + lane];
                uint32_t k = unpack_key(word);

                unsigned match_mask = __ballot_sync(
                    0xFFFFFFFFu, (lane < SLOTS_PER_SLAB) && (k == op.key));
                if (match_mask != 0) {
                    int match_lane = __ffs(match_mask) - 1;
                    uint64_t found_word =
                        __shfl_sync(0xFFFFFFFFu, word, match_lane);
                    out_res = unpack_val(found_word);
                    break;
                }
                // Lane 31 holds the next slab index
                curr_slab = __shfl_sync(
                    0xFFFFFFFFu, static_cast<uint32_t>(word & 0xFFFFFFFFu), 31);
            }
        } else if (op.type == OpsType::Delete) {
            record_slab_probe(tbl.probes, lane);
            while (curr_slab != NULL_SLAB) {
                uint64_t word = tbl.slabs[curr_slab * SLAB_WORDS + lane];
                uint32_t k = unpack_key(word);

                unsigned match_mask = __ballot_sync(
                    0xFFFFFFFFu, (lane < SLOTS_PER_SLAB) && (k == op.key));
                if (match_mask != 0) {
                    int match_lane = __ffs(match_mask) - 1;
                    if (lane == match_lane) {
                        tbl.slabs[curr_slab * SLAB_WORDS + lane] = empty_word;
                    }
                    out_res = 1;
                    break;
                }
                curr_slab = __shfl_sync(
                    0xFFFFFFFFu, static_cast<uint32_t>(word & 0xFFFFFFFFu), 31);
            }
        } else if (op.type == OpsType::INSERT) {
            uint32_t first_empty_slab = NULL_SLAB;
            int first_empty_lane = -1;
            bool updated_existing = false;

            while (curr_slab != NULL_SLAB) {
                record_slab_probe(tbl.probes, lane);
                uint64_t word = tbl.slabs[curr_slab * SLAB_WORDS + lane];
                uint32_t k = unpack_key(word);

                // 1. Check if key already exists in this slab
                unsigned match_mask = __ballot_sync(
                    0xFFFFFFFFu, (lane < SLOTS_PER_SLAB) && (k == op.key));
                if (match_mask != 0) {
                    int match_lane = __ffs(match_mask) - 1;
                    if (lane == match_lane) {
                        tbl.slabs[curr_slab * SLAB_WORDS + lane] =
                            pack_kv(op.key, op.value);
                    }
                    updated_existing = true;
                    out_res = 1;
                    break;
                }

                // 2. Record first empty slot seen along chain
                if (first_empty_slab == NULL_SLAB) {
                    unsigned empty_mask =
                        __ballot_sync(0xFFFFFFFFu, (lane < SLOTS_PER_SLAB) &&
                                                       (k == EMPTY_KEY));
                    if (empty_mask != 0) {
                        first_empty_slab = curr_slab;
                        first_empty_lane = __ffs(empty_mask) - 1;
                    }
                }
                curr_slab = __shfl_sync(
                    0xFFFFFFFFu, static_cast<uint32_t>(word & 0xFFFFFFFFu), 31);
            }

            if (!updated_existing) {
                if (first_empty_slab != NULL_SLAB) {
                    if (lane == first_empty_lane) {
                        tbl.slabs[first_empty_slab * SLAB_WORDS + lane] =
                            pack_kv(op.key, op.value);
                    }
                    out_res = 1;
                } else {
                    // Allocate a new slab from the pre-allocated pool and
                    // prepend to bucket
                    uint32_t new_slab = NULL_SLAB;
                    if (lane == 0) {
                        new_slab = atomicAdd(tbl.pool_bump, 1u);
                    }
                    new_slab = __shfl_sync(0xFFFFFFFFu, new_slab, 0);

                    if (new_slab < tbl.max_slabs) {
                        uint32_t old_head = tbl.bucket_heads[bucket];
                        uint64_t init_word = empty_word;
                        if (lane == 0) init_word = pack_kv(op.key, op.value);
                        if (lane == 31)
                            init_word = static_cast<uint64_t>(old_head);

                        tbl.slabs[new_slab * SLAB_WORDS + lane] = init_word;
                        __syncwarp();
                        if (lane == 0) {
                            __threadfence();
                            tbl.bucket_heads[bucket] = new_slab;
                        }
                        out_res = 1;
                    }
                }
            }
        }

        warp_unlock_bucket(tbl.bucket_locks, bucket, lane);

        if (lane == 0) {
            results[op_idx] = out_res;
        }
    }
}
} // namespace

struct GpuSlabLock::Impl {
    DeviceSlabTable dev{};
    cudaEvent_t start_evt{};
    cudaEvent_t stop_evt{};
};

GpuSlabLock::GpuSlabLock(size_t capacity) : pimpl_(std::make_unique<Impl>()) {
    // ~16 keys per bucket on average; pool has headroom for chaining
    pimpl_->dev.num_buckets =
        static_cast<uint32_t>(std::max<size_t>(1, capacity / 16));
    pimpl_->dev.max_slabs =
        static_cast<uint32_t>(std::max<size_t>(1024, (capacity / 16) * 2));

    CUDA_CHECK(
        cudaMalloc(&pimpl_->dev.slabs,
                   pimpl_->dev.max_slabs * SLAB_WORDS * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&pimpl_->dev.bucket_heads,
                          pimpl_->dev.num_buckets * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&pimpl_->dev.bucket_locks,
                          pimpl_->dev.num_buckets * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&pimpl_->dev.pool_bump, sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&pimpl_->dev.retries, sizeof(size_t)));
    CUDA_CHECK(cudaMalloc(&pimpl_->dev.probes, sizeof(size_t)));

    CUDA_CHECK(cudaEventCreate(&pimpl_->start_evt));
    CUDA_CHECK(cudaEventCreate(&pimpl_->stop_evt));
    clear();
}

GpuSlabLock::~GpuSlabLock() {
    if (pimpl_) {
        cudaFree(pimpl_->dev.slabs);
        cudaFree(pimpl_->dev.bucket_heads);
        cudaFree(pimpl_->dev.bucket_locks);
        cudaFree(pimpl_->dev.pool_bump);
        cudaFree(pimpl_->dev.retries);
        cudaFree(pimpl_->dev.probes);
        cudaEventDestroy(pimpl_->start_evt);
        cudaEventDestroy(pimpl_->stop_evt);
    }
}

void GpuSlabLock::clear() {
    CUDA_CHECK(cudaMemset(pimpl_->dev.bucket_heads, 0xFF,
                          pimpl_->dev.num_buckets * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(pimpl_->dev.bucket_locks, 0,
                          pimpl_->dev.num_buckets * sizeof(int)));
    CUDA_CHECK(cudaMemset(pimpl_->dev.pool_bump, 0, sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(pimpl_->dev.retries, 0, sizeof(size_t)));
    CUDA_CHECK(cudaMemset(pimpl_->dev.probes, 0, sizeof(size_t)));
}

void GpuSlabLock::execute(const BatchOp *d_ops, uint32_t *d_results,
                          size_t count, Metrics &metrics) {
    if (count == 0) return;

    CUDA_CHECK(cudaMemset(pimpl_->dev.retries, 0, sizeof(size_t)));
    CUDA_CHECK(cudaMemset(pimpl_->dev.probes, 0, sizeof(size_t)));

    const int threads_per_block = 256; // 8 warps per block
    const int warps_needed = static_cast<int>(count);
    const int blocks = std::min(1024, (warps_needed + 7) / 8);

    CUDA_CHECK(cudaEventRecord(pimpl_->start_evt));
    slab_batch_kernel<<<blocks, threads_per_block>>>(pimpl_->dev, d_ops,
                                                     d_results, count);

    CUDA_CHECK(cudaEventRecord(pimpl_->stop_evt));
    CUDA_CHECK(cudaEventSynchronize(pimpl_->stop_evt));
    CUDA_CHECK(cudaGetLastError());

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, pimpl_->start_evt, pimpl_->stop_evt));
    metrics.kernel_ms = static_cast<double>(ms);

    size_t host_retries = 0;
    CUDA_CHECK(cudaMemcpy(&host_retries, pimpl_->dev.retries, sizeof(size_t),
                          cudaMemcpyDeviceToHost));
    metrics.total_retries = host_retries;
    size_t host_probes = 0;
    CUDA_CHECK(cudaMemcpy(&host_probes, pimpl_->dev.probes, sizeof(size_t),
                          cudaMemcpyDeviceToHost));
    metrics.avg_probes =
        static_cast<double>(host_probes) / static_cast<double>(count);
}