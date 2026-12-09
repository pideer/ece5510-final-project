cmake_minimum_required (VERSION 4.0)
set(CMAKE_POLICY_VERSION_MINIMUM 3.5)

project ("hashbench" LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_ARCHITECTURES native)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)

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

target_compile_definitions(cuco INTERFACE
  $<$<COMPILE_LANGUAGE:CUDA>:CUCO_KERNEL=__global__>
  $<$<COMPILE_LANGUAGE:CUDA>:CUCO_SUPPRESS_KERNEL_WARNINGS=>
)
target_compile_options(cuco INTERFACE
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-extended-lambda>
)

CPMAddPackage(
  NAME bght
  GITHUB_REPOSITORY owensgroup/BGHT
  GIT_TAG main
  OPTIONS
     "build_tests OFF"
     "build_benchmarks OFF"
)

# Restore C++23 / CUDA 20 in case BGHT overwrote them
set(CMAKE_CXX_STANDARD 23 CACHE STRING "" FORCE)
set(CMAKE_CXX_STANDARD_REQUIRED ON CACHE BOOL "" FORCE)
set(CMAKE_CUDA_STANDARD 20 CACHE STRING "" FORCE)
set(CMAKE_CUDA_STANDARD_REQUIRED ON CACHE BOOL "" FORCE)

# Compile GpuBght.cu with C++17 / CUDA 17 in its own static library
add_library(ver_wrapper STATIC
  src/locks/GpuBght.cu
)

set_target_properties(ver_wrapper PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON
  CXX_EXTENSIONS OFF
  CUDA_STANDARD 17
  CUDA_STANDARD_REQUIRED ON
  CUDA_EXTENSIONS OFF
)

target_include_directories(ver_wrapper PRIVATE src src/include)
target_link_libraries(ver_wrapper PRIVATE CUDA::cudart bght )

target_compile_options(ver_wrapper PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:/Zc:preprocessor>
  $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<NOT:$<CONFIG:Debug>>>:-lineinfo>
)
target_compile_definitions(ver_wrapper PRIVATE
  WIN32_LEAN_AND_MEAN
  NOMINMAX
)

# Main executable stays on C++23 / CUDA 20
add_executable (hashbench
  src/main.cpp
  src/runner.cpp
  src/Config.cpp
  src/common/deviceInfo.cpp
  src/common/gpuInfo.cu
  src/locks/CpuLockFree.cpp
  src/locks/CpuRef.cpp
  src/locks/GpuSlabLock.cu
  src/locks/GpuCuCollect.cu
  src/locks/GpuCuckoo.cu
  src/tests/CorrectnessTest.cpp
  src/tests/ThroughputTest.cpp
  src/tests/ContentionTest.cpp
)

set_target_properties(hashbench PROPERTIES
    CXX_STANDARD 23
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
    CUDA_STANDARD 20
    CUDA_STANDARD_REQUIRED ON
    CUDA_EXTENSIONS OFF
)

target_include_directories(hashbench PRIVATE src src/include)
target_link_libraries(hashbench PRIVATE CUDA::cudart Threads::Threads cuco ver_wrapper)

target_compile_definitions(hashbench PRIVATE
  WIN32_LEAN_AND_MEAN
  NOMINMAX
)