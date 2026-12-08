#!/usr/bin/env bash
# Builds llama-server on Linux, for the card in this PC. One tester built it unchanged on Debian, for an RTX 3080 Ti.
# Needs: git, cmake 3.24 or newer, gcc or clang, and the CUDA Toolkit (13.1 is what the Windows build uses).
# Your CUDA must know your compiler: 13.0 refused GCC 16.2, 13.5.1 took it.
#   experimental/build-linux.sh [output folder]
# Set before, if you like:
#   ARCHS   card generations, for example "75-real;86-real;89-real;120-real" to build for other PCs too
#   JOBS    compile jobs at once, default: all processors
set -euo pipefail
src="$(cd "$(dirname "$0")/.." && pwd)"
out="${1:-$src/build-icecore}"
jobs="${JOBS:-$(nproc)}"
command -v cmake >/dev/null || { echo "cmake is missing"; exit 1; }
command -v nvcc >/dev/null || { echo "nvcc is missing: install the CUDA Toolkit and put its bin folder on the PATH"; exit 1; }

args=(-DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DGGML_RPC=OFF -DGGML_BLAS=OFF
      -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF
      -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_OPENSSL=OFF)
if [ -n "${ARCHS:-}" ]; then
    # for other PCs: these cards, and every x64 processor
    args+=(-DGGML_NATIVE=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON "-DCMAKE_CUDA_ARCHITECTURES=$ARCHS")
else
    # for this PC: real code for its own card, so an older driver has nothing left to compile
    args+=(-DGGML_NATIVE=ON -DCMAKE_CUDA_ARCHITECTURES=native)
fi
cmake -S "$src" -B "$out" "${args[@]}"
cmake --build "$out" --target llama-server -j "$jobs"
echo "Built $out/bin/llama-server"
