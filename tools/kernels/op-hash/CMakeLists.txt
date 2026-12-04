# Builds op-hash against an already-built llama.cpp tree without changing it.
#   cmake -S tools/kernels/op-hash -B <build> -G Ninja -DENGINE=<tree> -DENGINE_BUILD=<tree>/build-cuda
cmake_minimum_required(VERSION 3.16)
project(op-hash CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(ENGINE "" CACHE PATH "llama.cpp source tree")
set(ENGINE_BUILD "" CACHE PATH "llama.cpp build tree (has bin/libggml.so)")

add_executable(op-hash op-hash.cpp)
target_include_directories(op-hash PRIVATE ${ENGINE}/ggml/include)
target_link_directories(op-hash PRIVATE ${ENGINE_BUILD}/bin)
target_link_libraries(op-hash PRIVATE ggml ggml-base)
set_target_properties(op-hash PROPERTIES BUILD_RPATH ${ENGINE_BUILD}/bin)
