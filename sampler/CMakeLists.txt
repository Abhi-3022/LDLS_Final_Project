# Builds the pinned llama.cpp (CPU only) together with our sampler in one build tree.
#   cmake -S sampler -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
# Outputs: build/bin/rl-sampler, build/bin/llama-quantize, llama-cli, llama-perplexity, ...
cmake_minimum_required(VERSION 3.18)
project(rl_sampler C CXX)

set(LLAMA_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../third_party/llama.cpp)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(GGML_CUDA   OFF CACHE BOOL "" FORCE)
set(GGML_METAL  OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE ON  CACHE BOOL "" FORCE)
set(GGML_OPENMP ON  CACHE BOOL "" FORCE)
set(LLAMA_CURL  OFF CACHE BOOL "" FORCE)
set(LLAMA_OPENSSL OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON   ON  CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS    ON  CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS    OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER   OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_APP      OFF CACHE BOOL "" FORCE)

add_subdirectory(${LLAMA_DIR} llama.cpp)

find_package(OpenMP REQUIRED)
add_executable(rl-sampler rl_sampler.cpp)
target_include_directories(rl-sampler PRIVATE ${LLAMA_DIR}/vendor)
target_link_libraries(rl-sampler PRIVATE llama OpenMP::OpenMP_CXX)
target_compile_features(rl-sampler PRIVATE cxx_std_17)
