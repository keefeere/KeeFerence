#!/usr/bin/env bash
# Build an engine of the vendored Xolotl in place: engine/xolotl/build/<target>.
#
#   deploy/build-engine.sh [TARGET]      # TARGET: strata (default) or xolotl-inkling
#
# Needs an NVIDIA CUDA toolkit with nvcc (12.x or 13.x) and a C++ compiler it supports. cmake and ninja are taken
# from PATH or from the checkout's .venv; when missing they are installed into that .venv.
#
# Environment:
#   CUDA_ROOT              toolkit directory (default: where nvcc is, else /usr/local/cuda, /opt/cuda)
#   CUDA_ARCHS             CMake CUDA architectures, e.g. "86-real;120-real" (default: the cards nvidia-smi reports)
#   KEEFERENCE_BUILD_DIR   build directory (default: engine/xolotl/build)
#   KEEFERENCE_CMAKE_ARGS  extra arguments for the configure step
#   JOBS                   parallel jobs (default: all cores)
set -euo pipefail
target=${1:-strata}
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
src="$root/engine/xolotl"
build=${KEEFERENCE_BUILD_DIR:-$src/build}
say() { printf 'keeference build: %s\n' "$*"; }
die() { printf 'keeference build: error: %s\n' "$*" >&2; exit 1; }

[ -d "$root/.venv/bin" ] && PATH="$root/.venv/bin:$PATH"

nvcc=""
for c in "${CUDA_ROOT:+$CUDA_ROOT/bin/nvcc}" "$(command -v nvcc 2>/dev/null || true)" /usr/local/cuda/bin/nvcc /opt/cuda/bin/nvcc; do
  if [ -n "$c" ] && [ -x "$c" ]; then nvcc=$c; break; fi
done
[ -n "$nvcc" ] || die "the CUDA toolkit (nvcc) was not found. Install CUDA 12.x or 13.x from
    https://developer.nvidia.com/cuda-downloads (the driver alone is not enough), or set CUDA_ROOT, then run this again."
cuda_root=$(cd "$(dirname "$nvcc")/.." && pwd)
command -v c++ >/dev/null 2>&1 || command -v g++ >/dev/null 2>&1 || die "a C++ compiler is required (Ubuntu/Debian: sudo apt install build-essential)"
command -v git >/dev/null 2>&1 || die "git is required"

if ! command -v cmake >/dev/null 2>&1 || ! command -v ninja >/dev/null 2>&1; then
  [ -x "$root/.venv/bin/python" ] || die "cmake and ninja are required (or create $root/.venv first: see README.md)"
  say "installing cmake and ninja into $root/.venv ..."
  "$root/.venv/bin/python" -m pip install --disable-pip-version-check -q -r "$src/requirements-build.txt"
fi

archs=${CUDA_ARCHS:-}
if [ -z "$archs" ] && command -v nvidia-smi >/dev/null 2>&1; then
  archs=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | tr -d '. \r' | grep -E '^[0-9]+$' | sort -un \
          | sed 's/$/-real/' | paste -sd';' - || true)
fi
archs=${archs:-86-real;120-real}

say "target $target, CUDA at $cuda_root, architectures $archs"
( cd "$src" && bash tools/xolotl/fetch-llama.sh )
# shellcheck disable=SC2086
cmake -S "$src" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release "-DCMAKE_CUDA_ARCHITECTURES=$archs" \
  -DCMAKE_CUDA_COMPILER="$nvcc" -DCUDAToolkit_ROOT="$cuda_root" \
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_GGML_CUDA=ON -DSTRATA_MMQ_KQUANTS=ON \
  -DSTRATA_GGML_DIR="$src/third_party/llama.cpp" \
  -DSTRATA_BUILD_TESTS=OFF -DSTRATA_BUILD_CONVERSATION_TESTS=OFF ${KEEFERENCE_CMAKE_ARGS:-}
cmake --build "$build" --target "$target" -j "${JOBS:-$(nproc)}"
[ -x "$build/$target" ] || die "the build finished but $build/$target is missing"
say "built $build/$target"
