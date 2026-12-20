#!/bin/bash
# Runs inside gc-llm: build TensorRT Edge-LLM (v0.12.2, documented JetPack 7.2 Orin
# configure line) and then llama.cpp (CUDA, sm_87). Logs go to /job/out/.
set -uo pipefail
JOBS=${JOBS:-4}
cd /job/src/TensorRT-Edge-LLM
echo "=== edgellm configure $(date -Is)"
mkdir -p build && cd build
cmake .. \
    -DCMAKE_BUILD_TYPE=Release \
    -DTRT_PACKAGE_DIR=/usr \
    -DCMAKE_TOOLCHAIN_FILE=cmake/aarch64_linux_toolchain.cmake \
    -DEMBEDDED_TARGET=jetson-orin \
    -DCUDA_CTK_VERSION=13.2 \
    -DENABLE_CUTE_DSL=ALL > /job/out/build-edgellm.log 2>&1 || { echo "EDGELLM_CONFIGURE_FAILED"; tail -30 /job/out/build-edgellm.log; exit 1; }
echo "=== edgellm make $(date -Is)"
make -j"$JOBS" >> /job/out/build-edgellm.log 2>&1 || { echo "EDGELLM_MAKE_FAILED"; tail -40 /job/out/build-edgellm.log; exit 1; }
./bin/llm_build --help > /dev/null && ./bin/llm_inference --help > /dev/null && ls -la lib/libNvInfer_edgellm_plugin.so && echo "EDGELLM_GATE_OK"
ls bin/
echo "=== llama.cpp configure $(date -Is)"
cd /job/src/llama.cpp
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=87 -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_CURL=OFF > /job/out/build-llamacpp.log 2>&1 || { echo "LLAMA_CONFIGURE_FAILED"; tail -30 /job/out/build-llamacpp.log; exit 1; }
echo "=== llama.cpp build $(date -Is)"
cmake --build build -j"$JOBS" --target llama-bench llama-cli llama-server llama-quantize llama-perplexity \
    >> /job/out/build-llamacpp.log 2>&1 || { echo "LLAMA_BUILD_FAILED"; tail -40 /job/out/build-llamacpp.log; exit 1; }
./build/bin/llama-bench --help > /dev/null && echo "LLAMA_GATE_OK"
echo "=== done $(date -Is)"
