cmake_minimum_required (VERSION 3.24)

project ("hashbench" LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_ARCHITECTURES native)

set(PROBE_STATS OFF CACHE BOOL "enable probe counter.")

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

# Add source to this project's executable.
add_executable (hashbench
  src/main.cpp
  src/runner.cpp
  src/Config.cpp
  src/common/deviceInfo.cpp
  src/common/gpuInfo.cu
  src/locks/CpuLockFree.cpp
  src/locks/CpuRef.cpp
  src/tests/ThroughputTest.cpp
  src/locks/GpuSlabLock.cu
)

target_include_directories(hashbench PRIVATE src src/include)
target_link_libraries(hashbench PRIVATE CUDA::cudart Threads::Threads)
target_compile_options(hashbench PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo> 
$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>
        $<$<COMPILE_LANGUAGE:CXX>:/Zc:preprocessor>
)

# TODO: Add tests and install targets if needed.
