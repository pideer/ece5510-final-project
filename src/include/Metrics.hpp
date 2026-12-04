#pragma once

#include "config.hpp"
#include <sstream>

struct Metrics {
    double kernel_ms = 0.0;
    double total_ms = 0.0; // Includes H2D + D2H copies for GPU
    double throughput_mops = 0.0;
    uint64_t total_retries = 0; // Spin-lock wait iterations or CAS retries
    bool verified = false;

    std::string to_csv_row(const Config &cfg) const {
        std::ostringstream oss;
        oss << cfg.table_str << "," << cfg.test_str << "," << cfg.capacity
            << "," << cfg.numOps << "," << cfg.loadFactor << "," << kernel_ms
            << "," << total_ms << "," << throughput_mops << "," << total_retries
            << "," << (verified ? "PASS" : "FAIL");
        return oss.str();
    }
};