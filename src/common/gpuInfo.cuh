#pragma once

#include <string>

class GpuInfo {
  public:
    GpuInfo(int deviceId = 0);

    std::string getGpuName() const { return name_; }
    std::string getArchGen() const { return archGen_; }
    int getSmCount() const { return smCount_; }
    int getMaxPerSm() const { return maxPerSm_; }
    int getMaxPerBlock() const { return maxPerBlock_; }
    int getMaxThreads() const { return maxThreads_; }
    size_t getVramMb() const { return vramMb_; }

  private:
    int deviceId_;
    std::string name_;
    std::string archGen_;
    int smCount_ = 0;
    int maxPerSm_ = 0;
    int maxPerBlock_ = 0;
    int maxThreads_ = 0;
    size_t vramMb_ = 0;
};