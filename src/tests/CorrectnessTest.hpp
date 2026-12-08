#pragma once

#include "locks/CpuRef.hpp"
#include "tests/BaseTest.hpp"
#include <vector>

class CorrectnessTest : public BaseTest {
  public:
    void setup(const Config &cfg) override;
    Metrics run(HashTable &table, const Config &cfg) override;
    bool verify(HashTable &table) override;
    void end() override;

  private:
    std::vector<std::vector<BatchOp>> phases_;
    std::vector<std::vector<uint32_t>> phase_results_;
    std::unique_ptr<class CpuRef> reference_;

    BatchOp *d_ops_ = nullptr;
    uint32_t *d_results_ = nullptr;
    size_t max_phase_ops_ = 0;
};