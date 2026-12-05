cmake_minimum_required (VERSION 4.0)
set(CMAKE_POLICY_VERSION_MINIMUM 3.5)

project ("hashbench" LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_ARCHITECTURES native)

set(PROBE_STATS OFF CACHE BOOL "enable probe counter.")

include(cmake/CPM.cmake)

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

CPMAddPackage(
  NAME cuco
  GITHUB_REPOSITORY NVIDIA/cuCollections
  GIT_TAG dev
  OPTIONS
     "BUILD_TESTS OFF"
     "BUILD_BENCHMARKS OFF"
     "BUILD_EXAMPLES OFF"
)

CPMAddPackage(
  NAME bght
  GITHUB_REPOSITORY owensgroup/BGHT
  GIT_TAG main
  OPTIONS
     "build_tests OFF"
     "build_benchmarks OFF"
)

# Add source to this project's executable.
add_executable (hashbench
  src/main.cpp
  src/runner.cpp
  src/Config.cpp
  src/common/deviceInfo.cpp
  src/common/gpuInfo.cu
  src/tests/ThroughputTest.cpp
  src/locks/CpuLockFree.cpp
  src/locks/CpuRef.cpp
  src/locks/GpuSlabLock.cu
  src/locks/GpuSlabLockFree.cu
  src/locks/GpuCuCollect.cu
  src/locks/GpuBght.cu
)

target_include_directories(hashbench PRIVATE src src/include)
target_link_libraries(hashbench PRIVATE CUDA::cudart Threads::Threads bght cuco)
target_compile_options(hashbench PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo> 
$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>
        $<$<COMPILE_LANGUAGE:CXX>:/Zc:preprocessor>
)

# TODO: Add tests and install targets if needed.
