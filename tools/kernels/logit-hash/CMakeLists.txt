# Builds logit-hash against an already-built llama.cpp tree without changing it.
#   cmake -S tools/kernels/logit-hash -B <build> -G Ninja -DENGINE=<tree> -DENGINE_BUILD=<tree>/build-cuda
cmake_minimum_required(VERSION 3.16)
project(logit-hash CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(ENGINE "" CACHE PATH "llama.cpp source tree")
set(ENGINE_BUILD "" CACHE PATH "llama.cpp build tree (has bin/libllama.so)")

add_executable(logit-hash logit-hash.cpp)
target_include_directories(logit-hash PRIVATE
  ${ENGINE}/include ${ENGINE}/common ${ENGINE}/ggml/include ${ENGINE}/vendor)
target_link_directories(logit-hash PRIVATE ${ENGINE_BUILD}/bin)
target_link_libraries(logit-hash PRIVATE llama-common llama ggml ggml-base)
set_target_properties(logit-hash PROPERTIES BUILD_RPATH ${ENGINE_BUILD}/bin)
