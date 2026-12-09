#pragma once
#include <string>

using namespace std;

enum TableType {
    CpuRef,
    CpuLockFree,
    GpuSlabLock,
    GpuSlabLockFree,
    GpuBght,
    GpuCuCollect,
    GpuCuckoo
};
enum TestType { Correctness, Throughput, Contention };

struct Config {
    TableType table = CpuLockFree;
    std::string table_str = "cpu_lockfree";
    TestType test = Throughput;
    std::string test_str = "throughput";

    size_t capacity = 1000;
    size_t numOps = 1000;

    double loadFactor = 0.1;
    // Op mix, percentages must sum to 100
    int lookupPercent = 90;
    int insertPercent = 9;
    int deletePercent = 1;
    // Contention test key distribution
    uint32_t hotKeys = 16;
    int hotOpPercent = 90;

    int cpu_threads = 8;
    int device_id = 0;
};

string csv_header();
Config parse_args(int argc, char **argv);