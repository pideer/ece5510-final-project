#pragma once

#include "HashTable.hpp"
#include <vector>

class CpuLockFree : public HashTable {
  public:
    CpuLockFree(size_t capacity, int num_threads);
    bool on_device() const override { return false; }
    void clear() override;
    void execute(const BatchOp *ops, uint32_t *results, size_t count,
                 Metrics &metrics) override;

  private:
    size_t capacity_;
    int num_threads_;
    std::vector<std::atomic<uint64_t>> table_;

    uint64_t op_single(const BatchOp &op, uint64_t &retries, uint64_t &probes);
};