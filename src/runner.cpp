#include "runner.hpp"
#include "locks/CpuLockFree.hpp"
#include "locks/CpuRef.hpp"
#include "locks/GpuBght.cuh"
#include "locks/GpuCuCollect.cuh"
#include "locks/GpuCuckoo.cuh"
#include "locks/GpuSlabLock.cuh"
#include "tests/BaseTest.hpp"
#include "tests/ContentionTest.hpp"
#include "tests/CorrectnessTest.hpp"
#include "tests/ThroughputTest.hpp"
#include <iostream>

using namespace std;

namespace {

// ---- Adding a TABLE ---------------------------------------------------------
// 1. write tables/Foo.hpp/.cpp(.cu) deriving from HashTable
// 2. add a TableKind in Config.hpp (+ its name in Config.cpp)
// 3. add one `case` here and the include above
std::unique_ptr<HashTable> make_table(const Config &cfg) {
    switch (cfg.table) {
    case TableType::CpuRef:
        return std::make_unique<class CpuRef>(cfg.capacity);
    case TableType::CpuLockFree:
        return std::make_unique<class CpuLockFree>(cfg.capacity,
                                                   cfg.cpu_threads);
    case TableType::GpuSlabLock:
        return std::make_unique<class GpuSlabLock>(cfg.capacity);
    case TableType::GpuBght:
        return std::make_unique<class GpuBght>(cfg.capacity);
    case TableType::GpuCuCollect:
        return std::make_unique<class GpuCuCollect>(cfg.capacity,
                                                    cfg.loadFactor);
    case TableType::GpuCuckoo:
        return std::make_unique<class GpuCuckoo>(cfg.capacity);
    default:
        throw std::invalid_argument(std::string("table not implemented yet: ") +
                                    to_string(cfg.table));
    }
}

// ---- Adding a TEST ----------------------------------------------------------
// 1. write tests/FooTest.hpp/.cpp deriving from BaseTest
// 2. add a TestKind in Config.hpp (+ its name in Config.cpp)
// 3. add one `case` here and the include above
std::unique_ptr<BaseTest> make_test(const Config &cfg) {
    switch (cfg.test) {
    case TestType::Correctness:
        return std::make_unique<CorrectnessTest>();
    case TestType::Throughput:
        return std::make_unique<ThroughputTest>();
    case TestType::Contention:
        return std::make_unique<ContentionTest>();
    default:
        throw std::invalid_argument(std::string("test not implemented yet: ") +
                                    to_string(cfg.test));
    }
}

} // namespace

int run(const Config &cfg) {
    try {
        auto table = make_table(cfg);
        auto test = make_test(cfg);

        test->setup(cfg);
        Metrics metrics = test->run(*table, cfg);
        metrics.verified = test->verify(*table);
        test->end();

        // Single uniform CSV row output for run.py
        std::cout << metrics.to_csv_row(cfg) << "\n";
        return metrics.verified ? 0 : 2;

    } catch (const std::exception &e) {
        std::cerr << "[Runner Error] " << e.what() << "\n";
        return 1;
    }
}