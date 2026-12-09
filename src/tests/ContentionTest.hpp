#pragma once
#include "BaseTest.hpp"
#include <random>
#include <unordered_map>
#include <unordered_set>
#include <vector>

class ContentionTest : public BaseTest {
  public:
    void setup(const Config &cfg) override;
    Metrics run(HashTable &table, const Config &cfg) override;
    bool verify(HashTable &table) override;
    void end() override;

    std::vector<uint32_t> results;

  private:
    uint32_t pickKey(std::mt19937 &gen, const Config &cfg);

    std::vector<BatchOp> prefill_;
    std::vector<BatchOp> ops_;
    BatchOp *d_ops_ = nullptr;
    uint32_t *d_results_ = nullptr;

    // key -> every value that was ever inserted for it (for verify)
    std::unordered_map<uint32_t, std::unordered_set<uint32_t>> valid_values_;
    double hot_ratio_ = 0.0; // observed hottest-key share of ops
};