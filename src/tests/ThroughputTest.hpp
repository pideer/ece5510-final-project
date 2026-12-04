#pragma once

#include "locks/CpuRef.hpp"
#include "tests/BaseTest.hpp"
#include <vector>

class ThroughputTest : public BaseTest {
  public:
    void setup(const Config &cfg) override;
    Metrics run(HashTable &table, const Config &cfg) override;
    bool verify(HashTable &table) override;
    void end() override;

  private:
    std::vector<BatchOp> prefill_;
    std::vector<BatchOp> ops_;
    std::vector<uint32_t> results;
    std::unique_ptr<class CpuRef> reference;

    BatchOp *d_ops_ = nullptr;
    uint32_t *d_results_ = nullptr;
    size_t max_buf_elems_ = 0;
};