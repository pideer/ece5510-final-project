#pragma once

#include "config.hpp"
#include <sstream>

struct Metrics {
    double kernel_ms = 0.0;
    double total_ms = 0.0;
    double throughput_mops = 0.0;
    uint64_t total_retries = 0;
    double avg_probes = 0.0;
    bool verified = false;

    std::string to_csv_row(const Config &cfg) const {
        std::ostringstream oss;
        oss << cfg.table_str << "," << cfg.test_str << "," << ","
            << cfg.capacity << "," << cfg.numOps << "," << cfg.loadFactor << ","
            << cfg.lookupPercent << "," << cfg.insertPercent << ","
            << cfg.deletePercent << "," << cfg.hotKeys << ","
            << cfg.hotOpPercent << "," << cfg.cpu_threads << "," << kernel_ms
            << "," << total_ms << "," << throughput_mops << "," << total_retries
            << "," << avg_probes << "," << (verified ? "PASS" : "FAIL");
        return oss.str();
    }
};