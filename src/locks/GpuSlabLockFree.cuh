#pragma once
#include "HashTable.hpp"

class GpuSlabLockFree : public HashTable {
  public:
    GpuSlabLockFree(size_t capacity);
    ~GpuSlabLockFree() override;
    bool on_device() const override { return true; }
    void clear() override;
    void execute(const BatchOp *ops, uint32_t *results, size_t count,
                 Metrics &metrics) override;

  private:
    struct Impl;
    std::unique_ptr<Impl> pimpl_;
};