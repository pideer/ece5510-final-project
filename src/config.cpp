#include "config.hpp"
#include <algorithm>
#include <iostream>
#include <stdexcept>

namespace {
TableType parse_table(const std::string &s) {
    constexpr std::pair<std::string_view, TableType> map[] = {
        {"cpu_ref", TableType::CpuRef},
        {"cpu_lockfree", TableType::CpuLockFree},
        {"gpu_slablock", TableType::GpuSlabLock},
        {"gpu_slablockfree", TableType::GpuSlabLockFree},
        {"gpu_bght", TableType::GpuBght},
        {"gpu_cucollect", TableType::GpuCuCollect},
        {"gpu_cuckoo", TableType::GpuCuckoo},
        // add new types here
    };
    for (const auto &[name, value] : map)
        if (name == s) return value;
    throw std::invalid_argument(std::string("unknown ") + s);
}

TestType parse_test(const std::string &s) {
    constexpr std::pair<std::string_view, TestType> map[] = {
        {"throughput", TestType::Throughput},
        {"correctness", TestType::Correctness},
        {"contention", TestType::Contention},
        // add new types here
    };
    for (const auto &[name, value] : map)
        if (name == s) return value;
    throw std::invalid_argument(std::string("unknown ") + s);
}
} // namespace

string csv_header() { return string(); }

Config parse_args(int argc, char **argv) {
    Config c;
    for (int i = 1; i < argc; i++) {
        std::string flag = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc)
                throw std::invalid_argument("missing value for " + flag);
            i++;
            return argv[i];
        };
        if (flag == "--table") {
            c.table_str = next();
            c.table = parse_table(c.table_str);
        } else if (flag == "--test") {
            c.test_str = next();
            c.test = parse_test(c.test_str);
        } else if (flag == "--lookup")
            c.lookupPercent = std::stoi(next());
        else if (flag == "--insert")
            c.insertPercent = std::stoi(next());
        else if (flag == "--delete")
            c.deletePercent = std::stoi(next());
        else if (flag == "--cap" && i + 1 < argc)
            c.capacity = std::stoull(next());
        else if (flag == "--ops" && i + 1 < argc)
            c.numOps = std::stoull(next());
        else if (flag == "--load" && i + 1 < argc)
            c.loadFactor = std::stod(next());
        else if (flag == "--threads" && i + 1 < argc)
            c.cpu_threads = std::stoi(next());
        else if (flag == "--hotop" && i + 1 < argc)
            c.hotOpPercent = std::stoi(next());
        else if (flag == "--hotkey" && i + 1 < argc)
            c.hotKeys = std::stoi(next());
        else
            throw std::invalid_argument("unknown flag: " + flag);
    }
    return c;
}