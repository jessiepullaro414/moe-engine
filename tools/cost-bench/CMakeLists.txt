# Cost benchmarks for the cache simulator. Built by tools/build-trace.sh.
cmake_minimum_required(VERSION 3.18)
project(cost-bench CXX CUDA)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_ARCHITECTURES 86 CACHE STRING "")
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(ENGINE "" CACHE PATH "llama.cpp source tree")
set(ENGINE_BUILD "" CACHE PATH "llama.cpp build tree")

add_executable(expert-bench expert-bench.cpp)
target_include_directories(expert-bench PRIVATE ${ENGINE}/ggml/include)
target_link_directories(expert-bench PRIVATE ${ENGINE_BUILD}/bin)
target_link_libraries(expert-bench PRIVATE ggml ggml-base ggml-cpu)
set_target_properties(expert-bench PROPERTIES BUILD_RPATH ${ENGINE_BUILD}/bin)

add_executable(pcie-bench pcie-bench.cu)
