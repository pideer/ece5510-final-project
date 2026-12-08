#pragma once
#include "HashTable.hpp"

class GpuBght : public HashTable {
  public:
    GpuBght(size_t capacity);
    ~GpuBght() override = default;
    bool on_device() const override { return true; }
    void clear() override;
    void execute(const BatchOp *ops, uint32_t *results, size_t count,
                 Metrics &metrics) override;

  private:
    struct Impl;
    std::unique_ptr<Impl> pimpl_;
};