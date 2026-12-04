#pragma once
#include "types.hpp"
#include <Metrics.hpp>

class HashTable {
  public:
    virtual ~HashTable() = default;
    // Tells BaseTest whether ops/results pointers must live in VRAM (true) or
    // RAM (false)
    virtual bool on_device() const = 0;

    virtual void clear() = 0;

    virtual void execute(const BatchOp *ops, uint32_t *results, size_t count,
                         Metrics &metrics) = 0;
};