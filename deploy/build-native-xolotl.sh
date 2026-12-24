#!/usr/bin/env bash
# Build in an isolated Xolotl checkout. No services are changed.
set -euo pipefail
if (( $# != 2 )); then
    echo "Usage: $0 XOLOTL_SOURCE BUILD_DIR (set CUDA_ROOT, CUDA_HOST_CXX, NINJA)" >&2
    exit 2
fi
src=$(realpath "$1")
build=$(realpath -m "$2")
: "${CUDA_ROOT:?Set CUDA_ROOT to the toolkit directory}"
: "${CUDA_HOST_CXX:?Set CUDA_HOST_CXX to a compiler supported by nvcc}"
: "${NINJA:?Set NINJA to the ninja executable}"
cd "$src"
bash tools/xolotl/fetch-llama.sh
"${CMAKE:-cmake}" -S "$src" -B "$build" -G Ninja -DCMAKE_MAKE_PROGRAM="$NINJA" \
    -DCMAKE_BUILD_TYPE=Release "-DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCHS:-86;120}" \
    -DCMAKE_CUDA_COMPILER="$CUDA_ROOT/bin/nvcc" -DCUDAToolkit_ROOT="$CUDA_ROOT" \
    -DCMAKE_CUDA_HOST_COMPILER="$CUDA_HOST_CXX" -DCMAKE_CXX_COMPILER="$CUDA_HOST_CXX" \
    -DSTRATA_ENABLE_CUDA=ON -DSTRATA_GGML_CUDA=ON -DKEEFERENCE_CUDA_SHARED_RUNTIME=ON \
    -DSTRATA_GGML_DIR="$src/third_party/llama.cpp" -DSTRATA_BUILD_TESTS=OFF \
    -DSTRATA_BUILD_CONVERSATION_TESTS=OFF -DSTRATA_MMQ_KQUANTS=ON
"${CMAKE:-cmake}" --build "$build" --target xolotl-inkling --parallel "${JOBS:-5}"
