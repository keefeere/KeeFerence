#!/usr/bin/env bash
# Fetch the pinned upstream and build only its Inkling CUDA component.
set -euo pipefail
[[ $# == 1 ]] || { echo "Usage: $0 ISOLATED_BUILD_ROOT" >&2; exit 2; }
: "${CUDA_ROOT:?Set CUDA_ROOT to the toolkit directory}"
: "${CUDA_HOST_CXX:?Set CUDA_HOST_CXX to a compiler supported by nvcc}"
: "${NINJA:?Set NINJA to the ninja executable}"
root=$(realpath -m "$1")
rev=6a6db7ff58c283cf28d2b913404b5fa31a767eaa
src="$root/src"
if [[ ! -d $src/.git ]]; then git init -q "$src"; fi
if [[ $(git -C "$src" rev-parse --verify HEAD 2>/dev/null || true) != "$rev" ]]; then
    git -C "$src" fetch --depth=1 https://github.com/Niko1221/Strata.git "$rev"
    git -C "$src" checkout --detach FETCH_HEAD
fi
[[ $(git -C "$src" rev-parse HEAD) == "$rev" ]]
"${CMAKE:-cmake}" -S "$src/engine/src/inkling2" -B "$root/build-cuda" -G Ninja \
    -DCMAKE_MAKE_PROGRAM="$NINJA" -DCMAKE_BUILD_TYPE=Release \
    "-DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCHS:-86;120}" -DSTRATA_ENABLE_CUDA=ON \
    -DCMAKE_CUDA_COMPILER="$CUDA_ROOT/bin/nvcc" -DCUDAToolkit_ROOT="$CUDA_ROOT" \
    -DCMAKE_CUDA_HOST_COMPILER="$CUDA_HOST_CXX" -DCMAKE_CXX_COMPILER="$CUDA_HOST_CXX" \
    -DCMAKE_POSITION_INDEPENDENT_CODE=ON
"${CMAKE:-cmake}" --build "$root/build-cuda" --target strata-inkling --parallel "${JOBS:-5}"
