#pragma once
#include <chrono>
class CpuTimer {
  public:
    using Clock = std::chrono::steady_clock;

    CpuTimer() { start(); }
    void start() { t0_ = Clock::now(); }
    double elapsed_ms() const {
        return std::chrono::duration<double, std::milli>(Clock::now() - t0_)
            .count();
    }

  private:
    Clock::time_point t0_;
};