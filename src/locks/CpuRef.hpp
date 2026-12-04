#pragma once
#include "HashTable.hpp"
#include <unordered_map>

class CpuRef : public HashTable {
  public:
    explicit CpuRef(size_t capacity) { map_.reserve(capacity); }
    bool on_device() const override { return false; }
    void clear() override { map_.clear(); }
    void execute(const BatchOp *ops, uint32_t *results, size_t count,
                 Metrics &metrics) override;

  private:
    std::unordered_map<uint32_t, uint32_t> map_;
};