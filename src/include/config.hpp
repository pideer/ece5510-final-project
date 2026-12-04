#pragma once
#include <string>

using namespace std;

enum TableType { CpuRef, CpuLockFree, GpuSlabLock };
enum TestType { Throughput };

struct Config {
    TableType table = CpuLockFree;
    std::string table_str = "cpu_lockfree";
    TestType test = Throughput;
    std::string test_str = "throughput";

    double loadFactor = 0.0;
    // Op mix, percentages that must sum to 100 (e.g. 90/9/1).
    int lookupPercent = 90;
    int insertPercent = 9;
    int deletePercent = 1;

    int cpu_threads = 8;
    int device_id = 0;
    size_t capacity = 1 << 10;
    size_t numOps = 500;
};

string csv_header();
Config parse_args(int argc, char **argv);