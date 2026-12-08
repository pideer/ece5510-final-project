#include "CpuLockFree.hpp"
#include <iostream>
#include <thread>

namespace {
inline uint64_t pack_kv(uint32_t k, uint32_t v) {
    return (static_cast<uint64_t>(k) << 32) | static_cast<uint64_t>(v);
}
inline uint32_t unpack_key(uint64_t kv) {
    return static_cast<uint32_t>(kv >> 32);
}
inline uint32_t unpack_val(uint64_t kv) {
    return static_cast<uint32_t>(kv & 0xFFFFFFFFu);
}

inline size_t hash_key(uint32_t k, size_t cap) {
    k ^= k >> 16;
    k *= 0x85ebca6bu;
    k ^= k >> 13;
    k *= 0xc2b2ae35u;
    k ^= k >> 16;
    return static_cast<size_t>(k) % cap;
}
} // namespace

CpuLockFree::CpuLockFree(size_t capacity, int num_threads)
    : capacity_(capacity), num_threads_(num_threads), table_(capacity) {
    clear();
}

void CpuLockFree::clear() {
    uint64_t empty = pack_kv(EMPTY_KEY, NOT_FOUND_VAL);
    for (size_t i = 0; i < capacity_; i++)
        table_[i].store(empty, std::memory_order_relaxed);
}

void CpuLockFree::execute(const BatchOp *ops, uint32_t *results, size_t count,
                          Metrics &metrics) {
    if (count == 0) return;

    std::vector<std::thread> workers;
    workers.reserve(num_threads_);
    std::vector<uint64_t> retries(num_threads_, 0);
    std::vector<uint64_t> probes(num_threads_, 0);
    size_t chunk = (count + num_threads_ - 1) / num_threads_;

    for (int t = 0; t < num_threads_; t++) {
        size_t start = t * chunk;
        size_t end = std::min(start + chunk, count);
        if (start >= end) break; // dont spawn idle threads

        workers.emplace_back([&, t, start, end]() {
            uint64_t r = 0, p = 0;
            for (size_t i = start; i < end; ++i) {
                results[i] = static_cast<uint32_t>(op_single(ops[i], r, p));
            }
            retries[t] = r;
            probes[t] = p;
        });
    }

    for (auto &w : workers)
        w.join();
    for (uint64_t r : retries)
        metrics.total_retries += r;

    uint64_t sum_probes = 0;
    for (uint64_t p : probes)
        sum_probes += p;
    metrics.avg_probes =
        static_cast<double>(sum_probes) / static_cast<double>(count);
}

uint64_t CpuLockFree::op_single(const BatchOp &op, uint64_t &retries,
                                uint64_t &probes) {
    size_t idx = hash_key(op.key, capacity_);

    for (size_t probe = 0; probe < capacity_; probe++) {
        probes++;
        size_t slot = (idx + probe) % capacity_;
        uint64_t curr = table_[slot].load(std::memory_order_acquire);
        uint32_t key = unpack_key(curr);

        switch (op.type) {
        case INSERT: {
            if (key != EMPTY_KEY &&
                key != op.key) // removed: && key != TOMBSTONE_KEY
                continue;      // someone occupies this spot already
            uint64_t desired = pack_kv(op.key, op.value);
            if (table_[slot].compare_exchange_weak(curr, desired,
                                                   std::memory_order_acq_rel))
                return 1;

            retries++;
            probe--;
            break;
        }
        case LOOKUP:
            if (key == op.key) return unpack_val(curr);
            if (key == EMPTY_KEY) return NOT_FOUND_VAL;
            // lookup doesnt belong to this thread
            break;
        case Delete:
            if (key == EMPTY_KEY) return 0;
            if (key != op.key) continue;

            uint64_t empty = pack_kv(TOMBSTONE_KEY, NOT_FOUND_VAL);
            if (table_[slot].compare_exchange_weak(curr, empty,
                                                   std::memory_order_acq_rel))
                return 1;
            retries++;
            probe--;

            break;
        }
    }
    return (op.type == OpsType::LOOKUP) ? NOT_FOUND_VAL : 0;
}
