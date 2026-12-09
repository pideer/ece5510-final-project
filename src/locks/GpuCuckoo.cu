#include "GpuCuckoo.cuh"

#include "cuda_check.cuh"

#include <algorithm>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

// Lock-based bucketed cuckoo table (2 tables x 4-slot buckets, 64-bit key|value
// slots). One warp services one op; lanes 0..3 each own one slot of the bucket.
// Lock order: T0 bucket, then T1 bucket. Eviction steps hold a single lock.
// Keys EMPTY_KEY / TOMBSTONE_KEY are reserved. Delete writes EMPTY (no
// tombstones needed).

namespace {

constexpr uint32_t BUCKET_SIZE = 4;
constexpr uint32_t MAX_EVICTIONS = 256;
constexpr uint32_t MAX_SPIN_ITERS = 1000000u;
constexpr unsigned FULL = 0xFFFFFFFFu;

struct DeviceTable {
    uint64_t *buckets[2];
    int *locks[2];
    size_t *retries;
    size_t *probes;
    uint32_t num_buckets;
};

__device__ __forceinline__ uint64_t pack(uint32_t k, uint32_t v) {
    return (static_cast<uint64_t>(k) << 32) | v;
}
__device__ __forceinline__ uint32_t key_of(uint64_t kv) {
    return static_cast<uint32_t>(kv >> 32);
}
__device__ __forceinline__ uint32_t val_of(uint64_t kv) {
    return static_cast<uint32_t>(kv);
}

// volatile => bypass L1, so lock-free lookups never read stale slots
__device__ __forceinline__ uint64_t ld(const uint64_t *p) {
    return *reinterpret_cast<const volatile uint64_t *>(p);
}
__device__ __forceinline__ void st(uint64_t *p, uint64_t v) {
    *reinterpret_cast<volatile uint64_t *>(p) = v;
}

__device__ __forceinline__ uint32_t mix32(uint32_t k, uint32_t seed) {
    k ^= seed;
    k ^= k >> 16;
    k *= 0x85ebca6bu;
    k ^= k >> 13;
    k *= 0xc2b2ae35u;
    k ^= k >> 16;
    return k;
}
__device__ __forceinline__ uint32_t h0(uint32_t k, uint32_t n) {
    return mix32(k, 0x9747b28cu) % n;
}
__device__ __forceinline__ uint32_t h1(uint32_t k, uint32_t n) {
    return mix32(k, 0x3c6ef372u) % n;
}
__device__ __forceinline__ uint32_t hash_for(int t, uint32_t k, uint32_t n) {
    return t == 0 ? h0(k, n) : h1(k, n);
}

// Warp leader spins (avoids intra-warp SIMT deadlock). Result is warp-uniform.
__device__ bool lock(int *l, int lane, size_t *retries) {
    int ok = 1;
    if (lane == 0) {
        uint32_t spins = 0;
        while (atomicCAS(l, 0, 1) != 0) {
            if (++spins >= MAX_SPIN_ITERS) {
                ok = 0;
                break;
            }
        }
#ifdef COLLECT_STATS
        if (spins) atomicAdd(retries, static_cast<size_t>(spins));
#endif
        if (ok) __threadfence();
    }
    return __shfl_sync(FULL, ok, 0) != 0;
}

__device__ void unlock(int *l, int lane) {
    __threadfence(); // every lane publishes its own slot write
    __syncwarp();
    if (lane == 0) atomicExch(l, 0);
}

struct Scan {
    uint64_t kv;
    unsigned match, free;
};

__device__ Scan scan(const DeviceTable &t, int tbl, uint32_t b, uint32_t key,
                     int lane) {
#ifdef COLLECT_STATS
    if (lane == 0) atomicAdd(t.probes, 1ULL);
#endif
    const bool in = lane < static_cast<int>(BUCKET_SIZE);
    Scan s;
    s.kv = in ? ld(t.buckets[tbl] + size_t(b) * BUCKET_SIZE + lane)
              : pack(EMPTY_KEY, NOT_FOUND_VAL);
    s.match = __ballot_sync(FULL, in && key_of(s.kv) == key);
    s.free = __ballot_sync(FULL, in && key_of(s.kv) == EMPTY_KEY);
    return s;
}

__device__ bool do_insert(const DeviceTable &t, uint32_t key, uint32_t val,
                          int lane) {
    const uint32_t b0 = h0(key, t.num_buckets), b1 = h1(key, t.num_buckets);
    if (!lock(&t.locks[0][b0], lane, t.retries)) return false;
    if (!lock(&t.locks[1][b1], lane, t.retries)) {
        unlock(&t.locks[0][b0], lane);
        return false;
    }

    uint64_t *p0 = t.buckets[0] + size_t(b0) * BUCKET_SIZE;
    uint64_t *p1 = t.buckets[1] + size_t(b1) * BUCKET_SIZE;
    Scan s0 = scan(t, 0, b0, key, lane);
    Scan s1 = scan(t, 1, b1, key, lane);
    const uint64_t kv = pack(key, val);

    // Update existing key, or take a free slot (both locks held => no
    // duplicates).
    uint64_t *dst = nullptr;
    unsigned m = 0;
    if (s0.match) {
        dst = p0;
        m = s0.match;
    } else if (s1.match) {
        dst = p1;
        m = s1.match;
    } else if (s0.free) {
        dst = p0;
        m = s0.free;
    } else if (s1.free) {
        dst = p1;
        m = s1.free;
    }

    uint64_t carried = 0;
    if (dst) {
        if (lane == __ffs(m) - 1) st(dst + lane, kv);
    } else {
        // Both full: swap into T0 bucket, carry the victim onward.
        const int vs = mix32(key, 0x1234567u) & (BUCKET_SIZE - 1);
        carried = __shfl_sync(FULL, s0.kv, vs);
        if (lane == vs) st(p0 + lane, kv);
    }
    unlock(&t.locks[1][b1], lane);
    unlock(&t.locks[0][b0], lane);
    if (dst) return true;

    // Eviction chain, one lock at a time.
    int tbl = 1;
    for (uint32_t e = 1; e <= MAX_EVICTIONS; ++e) {
        const uint32_t ck = key_of(carried);
        const uint32_t cb = hash_for(tbl, ck, t.num_buckets);
        if (!lock(&t.locks[tbl][cb], lane, t.retries)) return false;
        uint64_t *p = t.buckets[tbl] + size_t(cb) * BUCKET_SIZE;
        Scan s = scan(t, tbl, cb, ck, lane);
        if (s.free) {
            if (lane == __ffs(s.free) - 1) st(p + lane, carried);
            unlock(&t.locks[tbl][cb], lane);
            return true;
        }
        const int vs = mix32(ck, e) & (BUCKET_SIZE - 1);
        const uint64_t victim = __shfl_sync(FULL, s.kv, vs);
        if (lane == vs) st(p + lane, carried);
        unlock(&t.locks[tbl][cb], lane);
        carried = victim;
        tbl ^= 1;
    }
    return false; // chain too long: table too full (the last carried key is
                  // lost)
}

__device__ bool do_delete(const DeviceTable &t, uint32_t key, int lane) {
    const uint32_t b0 = h0(key, t.num_buckets), b1 = h1(key, t.num_buckets);
    if (!lock(&t.locks[0][b0], lane, t.retries)) return false;
    if (!lock(&t.locks[1][b1], lane, t.retries)) {
        unlock(&t.locks[0][b0], lane);
        return false;
    }

    bool found = false;
    for (int tbl = 0; tbl < 2 && !found; ++tbl) {
        const uint32_t b = tbl == 0 ? b0 : b1;
        Scan s = scan(t, tbl, b, key, lane);
        if (s.match) {
            if (lane == __ffs(s.match) - 1)
                st(t.buckets[tbl] + size_t(b) * BUCKET_SIZE + lane,
                   pack(EMPTY_KEY, NOT_FOUND_VAL));
            found = true;
        }
    }
    unlock(&t.locks[1][b1], lane);
    unlock(&t.locks[0][b0], lane);
    return found;
}

__device__ uint32_t do_lookup(const DeviceTable &t, uint32_t key, int lane) {
    for (int tbl = 0; tbl < 2; ++tbl) {
        Scan s = scan(t, tbl, hash_for(tbl, key, t.num_buckets), key, lane);
        if (s.match) return val_of(__shfl_sync(FULL, s.kv, __ffs(s.match) - 1));
    }
    return NOT_FOUND_VAL;
}

__global__ void cuckoo_kernel(DeviceTable t, const BatchOp *__restrict__ ops,
                              uint32_t *__restrict__ results, size_t count) {
    const size_t gtid = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int lane = threadIdx.x & 31;
    const size_t warp = gtid / 32, nwarps = size_t(gridDim.x) * blockDim.x / 32;

    for (size_t i = warp; i < count; i += nwarps) {
        const BatchOp op = ops[i];
        uint32_t out;
        if (op.key == EMPTY_KEY || op.key == TOMBSTONE_KEY)
            out = (op.type == OpsType::LOOKUP) ? NOT_FOUND_VAL : 0u;
        else if (op.type == OpsType::LOOKUP)
            out = do_lookup(t, op.key, lane);
        else if (op.type == OpsType::Delete)
            out = do_delete(t, op.key, lane) ? 1u : 0u;
        else
            out = do_insert(t, op.key, op.value, lane) ? 1u : 0u;
        if (lane == 0) results[i] = out;
    }
}

} // namespace

struct GpuCuckoo::Impl {
    DeviceTable dev{};
    cudaEvent_t start{}, stop{};
};

GpuCuckoo::GpuCuckoo(size_t capacity) : pimpl_(std::make_unique<Impl>()) {
    const size_t slots = std::max<size_t>(2 * BUCKET_SIZE, capacity);
    auto &d = pimpl_->dev;
    d.num_buckets =
        static_cast<uint32_t>(std::max<size_t>(1, slots / (2 * BUCKET_SIZE)));
    for (int t = 0; t < 2; ++t) {
        CUDA_CHECK(
            cudaMalloc(&d.buckets[t],
                       size_t(d.num_buckets) * BUCKET_SIZE * sizeof(uint64_t)));
        CUDA_CHECK(
            cudaMalloc(&d.locks[t], size_t(d.num_buckets) * sizeof(int)));
    }
    CUDA_CHECK(cudaMalloc(&d.retries, sizeof(size_t)));
    CUDA_CHECK(cudaMalloc(&d.probes, sizeof(size_t)));
    CUDA_CHECK(cudaEventCreate(&pimpl_->start));
    CUDA_CHECK(cudaEventCreate(&pimpl_->stop));
    clear();
}

GpuCuckoo::~GpuCuckoo() {
    if (!pimpl_) return;
    auto &d = pimpl_->dev;
    for (int t = 0; t < 2; ++t) {
        cudaFree(d.buckets[t]);
        cudaFree(d.locks[t]);
    }
    cudaFree(d.retries);
    cudaFree(d.probes);
    cudaEventDestroy(pimpl_->start);
    cudaEventDestroy(pimpl_->stop);
}

void GpuCuckoo::clear() {
    auto &d = pimpl_->dev;
    for (int t = 0; t < 2; ++t) {
        // 0xFF fill => key == EMPTY_KEY, value == NOT_FOUND_VAL
        CUDA_CHECK(
            cudaMemset(d.buckets[t], 0xFF,
                       size_t(d.num_buckets) * BUCKET_SIZE * sizeof(uint64_t)));
        CUDA_CHECK(
            cudaMemset(d.locks[t], 0, size_t(d.num_buckets) * sizeof(int)));
    }
    CUDA_CHECK(cudaMemset(d.retries, 0, sizeof(size_t)));
    CUDA_CHECK(cudaMemset(d.probes, 0, sizeof(size_t)));
}

void GpuCuckoo::execute(const BatchOp *ops, uint32_t *results, size_t count,
                        Metrics &metrics) {
    if (count == 0) return;
    auto &d = pimpl_->dev;
    CUDA_CHECK(cudaMemset(d.retries, 0, sizeof(size_t)));
    CUDA_CHECK(cudaMemset(d.probes, 0, sizeof(size_t)));

    const int blocks = static_cast<int>(
        std::min<size_t>(1024, std::max<size_t>(1, (count + 7) / 8)));
    CUDA_CHECK(cudaEventRecord(pimpl_->start));
    cuckoo_kernel<<<blocks, 256>>>(d, ops, results, count); // 8 warps/block
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(pimpl_->stop));
    CUDA_CHECK(cudaEventSynchronize(pimpl_->stop));

    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, pimpl_->start, pimpl_->stop));
    metrics.kernel_ms += ms;

    size_t r = 0, p = 0;
    CUDA_CHECK(cudaMemcpy(&r, d.retries, sizeof(r), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&p, d.probes, sizeof(p), cudaMemcpyDeviceToHost));
    metrics.total_retries += r;
    metrics.avg_probes = double(p) / double(count);
}