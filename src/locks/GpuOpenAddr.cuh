#pragma once
#include "HashTable.hpp"

class GpuOpenAddr : public HashTable {
  public:
    GpuOpenAddr(size_t capacity);
    ~GpuOpenAddr() override;
    bool on_device() const override { return true; }
    void clear() override;
    void execute(const BatchOp *ops, uint32_t *results, size_t count,
                 Metrics &metrics) override;
};