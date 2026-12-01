# Builds moe-trace against an already-built llama.cpp tree without changing it.
#   cmake -S tools/moe-trace -B <build> -G Ninja -DENGINE=/root/moe-engine/engine -DENGINE_BUILD=<engine>/build-cuda
cmake_minimum_required(VERSION 3.16)
project(moe-trace CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(ENGINE "" CACHE PATH "llama.cpp source tree")
set(ENGINE_BUILD "" CACHE PATH "llama.cpp build tree (has bin/libllama.so)")

add_executable(moe-trace moe-trace.cpp)
target_include_directories(moe-trace PRIVATE
  ${ENGINE}/include ${ENGINE}/common ${ENGINE}/ggml/include ${ENGINE}/vendor)
target_link_directories(moe-trace PRIVATE ${ENGINE_BUILD}/bin)
target_link_libraries(moe-trace PRIVATE llama-common llama ggml ggml-base)
set_target_properties(moe-trace PROPERTIES BUILD_RPATH ${ENGINE_BUILD}/bin)
