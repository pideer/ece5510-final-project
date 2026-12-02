#include "gpuInfo.cuh"

#include <cuda_runtime.h>
#include <stdexcept>

GpuInfo::GpuInfo(int deviceId) : deviceId_(deviceId) {
    cudaDeviceProp prop{};
    cudaError_t err = cudaGetDeviceProperties(&prop, deviceId_);
    if (err != cudaSuccess) {
        throw std::runtime_error(
            std::string("Failed to get CUDA device properties: ") +
            cudaGetErrorString(err));
    }

    name_ = prop.name;
    archGen_ = std::to_string(prop.major) + "." + std::to_string(prop.minor);
    smCount_ = prop.multiProcessorCount;
    maxPerSm_ = prop.maxBlocksPerMultiProcessor;
    maxPerBlock_ = prop.maxThreadsPerBlock;
    maxThreads_ = prop.multiProcessorCount * prop.maxThreadsPerMultiProcessor;
    vramMb_ = prop.totalGlobalMem / (1024 * 1024);
}
