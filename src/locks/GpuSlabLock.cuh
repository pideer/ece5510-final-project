#pragma once
#include "HashTable.hpp"

class GpuSlabLock : public HashTable {
  public:
    GpuSlabLock(size_t capacity);
    ~GpuSlabLock() override;
    bool on_device() const override { return true; }
    void clear() override;
    void execute(const BatchOp *ops, uint32_t *results, size_t count,
                 Metrics &metrics) override;

  private:
    struct Impl;
    std::unique_ptr<Impl> pimpl_;
};