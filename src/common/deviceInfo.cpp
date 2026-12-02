#include "deviceInfo.hpp"

#include "gpuInfo.cuh"
#include <array>
#include <cstring>
#include <intrin.h>
#include <iostream>
#include <string>
#include <vector>
#include <windows.h>

std::string getCpuName() {
    std::string name;
    std::array<int, 4> cpuInfo{};
    char brand[49] = {};

    __cpuid(cpuInfo.data(), 0x80000000);
    unsigned int maxExtendedId = static_cast<unsigned int>(cpuInfo[0]);

    if (maxExtendedId >= 0x80000004) {
        __cpuid(cpuInfo.data(), 0x80000002);
        std::memcpy(brand, cpuInfo.data(), sizeof(cpuInfo));

        __cpuid(cpuInfo.data(), 0x80000003);
        std::memcpy(brand + 16, cpuInfo.data(), sizeof(cpuInfo));

        __cpuid(cpuInfo.data(), 0x80000004);
        std::memcpy(brand + 32, cpuInfo.data(), sizeof(cpuInfo));
        name = std::string(brand);
    } else {
        name = "Unknown CPU";
    }
    return name;
}

int getThreadCount() {
    SYSTEM_INFO sysInfo;
    GetNativeSystemInfo(&sysInfo);
    return sysInfo.dwNumberOfProcessors;
}

int getCoreCount() {
    // required buffer size
    DWORD bufferSize = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr,
                                     &bufferSize);
    if (GetLastError() != ERROR_INSUFFICIENT_BUFFER) {
        return 0;
    }

    std::vector<BYTE> buffer(bufferSize);
    if (!GetLogicalProcessorInformationEx(
            RelationProcessorCore,
            reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(
                buffer.data()),
            &bufferSize)) {
        return 0;
    }

    DWORD physicalCores = 0;
    BYTE *ptr = buffer.data();
    BYTE *end = buffer.data() + bufferSize;

    // Each RelationProcessorCore entry represents one physical core
    while (ptr < end) {
        auto *info =
            reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(ptr);
        if (info->Relationship == RelationProcessorCore) {
            physicalCores++;
        }
        ptr += info->Size;
    }

    return physicalCores;
}

void showSystemStats(int deviceId) {
    std::cout << "=============================================\n";
    std::cout << "CPU\t" << getCpuName() << '\n';
    std::cout << "Cores\t" << getCoreCount() << '\n';
    std::cout << "Threads\t" << getThreadCount() << '\n';
    std::cout << '\n';

    GpuInfo gpu(deviceId);
    std::cout << "GPU\t" << gpu.getGpuName() << '\n';
    std::cout << "Arch\t" << gpu.getArchGen() << '\n';
    std::cout << "SM Count\t" << gpu.getSmCount() << '\n';
    std::cout << "Max per SM\t" << gpu.getMaxPerSm() << '\n';
    std::cout << "Max per Block\t" << gpu.getMaxPerBlock() << '\n';
    std::cout << "Max Threads\t" << gpu.getMaxThreads() << '\n';
    std::cout << "VRAM\t" << gpu.getVramMb() << " (Mb)\n";
    std::cout << "=============================================\n";
}