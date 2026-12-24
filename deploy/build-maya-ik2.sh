#!/usr/bin/env bash
# Build maya-ik2 (alesha-pro/maya-inkling-mini) for a KeeFerence `maya-ik2` card, isolated from services.
#
#   deploy/build-maya-ik2.sh SRC_DIR engine          # the engine, with the KeeFerence DONE-drafts patch
#   deploy/build-maya-ik2.sh SRC_DIR vision-cuda     # maya-vision on an NVIDIA card (needs NVML_INCLUDE)
#   deploy/build-maya-ik2.sh SRC_DIR vision-vulkan   # maya-vision on any Vulkan GPU (e.g. an integrated Radeon 780M)
#   deploy/build-maya-ik2.sh SRC_DIR weights MODELS_DIR
#
# Env: CUDA_ROOT, CUDA_HOST_CXX (a g++ nvcc accepts), NINJA; CUDA_ARCHS (86;120), JOBS (5).
# vision-cuda: NVML_INCLUDE = a directory with nvml.h (pip wheel nvidia-nvml-dev 13.x: nvidia/cu13/include).
# vision-vulkan: system vulkan-headers, spirv-headers, glslc. A conda compiler does not search /usr/include, so a
# directory with symlinks to only vulkan/, vk_video/ and spirv/ is added to the include path (not all of /usr/include).
# Recorded on the test host 24.11.2026; the steps were run one by one there, not this file end to end.
set -euo pipefail
(( $# >= 2 )) || { sed -n 2,13p "$0" >&2; exit 2; }
src=$(realpath -m "$1"); step=$2
rev=27daec5e608aa59dab45184e82a1f0611ea7c1aa
llama_tag=b12590
here=$(cd "$(dirname "$0")" && pwd)
patch_file="$here/patches/maya-ik2-27daec5e-done-drafts.patch"
cmake=${CMAKE:-cmake}; jobs=${JOBS:-5}

fetch() {
    if [[ ! -d $src/.git ]]; then git clone --filter=blob:none https://github.com/alesha-pro/maya-inkling-mini "$src"; fi
    git -C "$src" fetch -q origin "$rev" 2>/dev/null || true
    git -C "$src" checkout -q "$rev"
    [[ $(git -C "$src" rev-parse HEAD) == "$rev" ]]
}
llama() {
    [[ -d $src/third_party/llama.cpp-$llama_tag ]] ||
        git clone --depth 1 -b "$llama_tag" https://github.com/ggml-org/llama.cpp "$src/third_party/llama.cpp-$llama_tag"
}
need_cuda() {
    : "${CUDA_ROOT:?Set CUDA_ROOT}"; : "${CUDA_HOST_CXX:?Set CUDA_HOST_CXX}"; : "${NINJA:?Set NINJA}"
}

case $step in
engine)
    need_cuda; fetch
    # DONE reports this request's DSpark drafts (the stock build reports only the suffix verifier's, off by default)
    if git -C "$src" apply --check "$patch_file" 2>/dev/null; then git -C "$src" apply "$patch_file"; fi
    # snapshot points (snap=..., one before the prompt's last token, a parked conversation's lowest): a regenerate,
    # an edited last message and another conversation with the same system prompt reuse the cached prefix
    snap_patch="$here/patches/maya-ik2-27daec5e-snap-points.patch"
    if git -C "$src" apply --check "$snap_patch" 2>/dev/null; then git -C "$src" apply "$snap_patch"; fi
    "$cmake" -S "$src" -B "$src/build" -G Ninja -DCMAKE_MAKE_PROGRAM="$NINJA" -DCMAKE_BUILD_TYPE=Release \
        -DSTRATA_ENABLE_CUDA=ON "-DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCHS:-86;120}" \
        -DCMAKE_CUDA_COMPILER="$CUDA_ROOT/bin/nvcc" -DCUDAToolkit_ROOT="$CUDA_ROOT" \
        -DCMAKE_CUDA_HOST_COMPILER="$CUDA_HOST_CXX" -DCMAKE_CXX_COMPILER="$CUDA_HOST_CXX" -DSTRATA_BUILD_TESTS=OFF
    "$cmake" --build "$src/build" -j "$jobs" --target maya-ik2 ;;
vision-cuda)
    need_cuda; : "${NVML_INCLUDE:?Set NVML_INCLUDE to a directory with nvml.h}"; fetch; llama
    # STRATA_VISION_CUDA, not GGML_CUDA: tools/vision/CMakeLists.txt forces GGML_CUDA from it
    "$cmake" -S "$src/tools/vision" -B "$src/build-vision" -G Ninja -DCMAKE_MAKE_PROGRAM="$NINJA" \
        -DCMAKE_BUILD_TYPE=Release -DLLAMA_DIR="$src/third_party/llama.cpp-$llama_tag" -DSTRATA_VISION_CUDA=ON \
        "-DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCHS:-86;120}" -DCMAKE_CUDA_COMPILER="$CUDA_ROOT/bin/nvcc" \
        -DCUDAToolkit_ROOT="$CUDA_ROOT" -DCMAKE_CUDA_HOST_COMPILER="$CUDA_HOST_CXX" \
        -DCMAKE_CXX_COMPILER="$CUDA_HOST_CXX" "-DCMAKE_CUDA_FLAGS=-I$NVML_INCLUDE" "-DCMAKE_CXX_FLAGS=-I$NVML_INCLUDE"
    "$cmake" --build "$src/build-vision" -j "$jobs" --target maya-vision ;;
vision-vulkan)
    : "${NINJA:?Set NINJA}"; fetch; llama
    inc="$src/build-vision-vk-include"; mkdir -p "$inc"
    for d in vulkan vk_video spirv; do [[ -e /usr/include/$d ]] && ln -sfn "/usr/include/$d" "$inc/$d"; done
    cxx=${CUDA_HOST_CXX:-c++}
    "$cmake" -S "$src/tools/vision" -B "$src/build-vision-vk" -G Ninja -DCMAKE_MAKE_PROGRAM="$NINJA" \
        -DCMAKE_BUILD_TYPE=Release -DLLAMA_DIR="$src/third_party/llama.cpp-$llama_tag" -DGGML_VULKAN=ON \
        -DCMAKE_CXX_COMPILER="$cxx" "-DCMAKE_CXX_FLAGS=-I$inc" "-DCMAKE_C_FLAGS=-I$inc"
    "$cmake" --build "$src/build-vision-vk" -j "$jobs" --target maya-vision ;;
weights)
    (( $# == 3 )) || { echo "weights needs MODELS_DIR" >&2; exit 2; }
    mkdir -p "$3"; cd "$3"
    get() {   # url file sha256
        [[ -f $2 ]] || { curl -fL --retry 5 --retry-all-errors -C - -o "$2.part" "$1"; mv "$2.part" "$2"; }
        echo "$3  $2" | sha256sum -c -
    }
    # Old_Support: arch `inkling2`. The main-branch GGUF moved to `inkling2_loop`, which maya-ik2 @27daec5e
    # refuses ("no key inkling2.block_count").
    get https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/Old_Support/Inkling-2-Mini-UD-Q4_K_XL.gguf_file \
        Inkling-2-Mini-UD-Q4_K_XL.gguf e62d463c135ffe283df8d94b279a96ca145ac128b52ce854478613045bf4de15
    get https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/main/mtp.safetensors \
        mtp.safetensors 7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2
    get https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/mmproj-BF16.gguf \
        mmproj-BF16.gguf 2c165c78790e78a3f45a2d1e9e931083e52ee69d45ff2a0dc9c281fdf1a666e7 ;;
*) echo "unknown step $step" >&2; exit 2 ;;
esac
