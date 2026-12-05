#pragma once
#include "HashTable.hpp"

class GpuCuCollect : public HashTable {
  public:
    GpuCuCollect(size_t capacity);
    ~GpuCuCollect() override;
    bool on_device() const override { return true; }
    void clear() override;
    void execute(const BatchOp *ops, uint32_t *results, size_t count,
                 Metrics &metrics) override;
};