#!/usr/bin/env bash
# Isolated text-only smoke test. Never stops a service or replaces a shared runtime.
set -euo pipefail

root=${INKLING_LAB_DIR:-"$HOME/KeeFerence-data/lab/inkling2-b12651"}
model="$root/Inkling-2-Mini-UD-Q8_K_XL.gguf"
runtime="$root/runtime"
release=https://github.com/ggml-org/llama.cpp/releases/download/b12651
asset=llama-b12651-bin-ubuntu-cuda-13.5-x64.tar.gz
revision=800c946d7b9c830c86290df49afbbe91db8455f5
model_url=https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/$revision/Mainline_Support/Inkling-2-Mini-UD-Q8_K_XL.gguf_file
model_sha=2da51788d43a17e1f033bec420fa83ba9cb87ac1f0130dc9135a4d2ed2678b68
projector="$root/mmproj-Inkling-2-Mini-Q8_0.gguf"
projector_url=https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/resolve/e8a2cecf0e78914f07cc27b9be711a9b2c7561d9/mmproj-Inkling-2-Mini-Q8_0.gguf
projector_sha=233287272ec5ac39b4168677aba54a4c024f202410f5629fac1830e1059f8abb

verify() { printf '%s  %s\n' "$2" "$1" | sha256sum --check --status; }
fetch() {
    local target=$1 url=$2 sha=$3
    if [[ ! -f $target ]]; then
        curl -fLsS --retry 3 --connect-timeout 15 --continue-at - --output "$target.part" "$url"
        verify "$target.part" "$sha" || { echo "SHA-256 mismatch: $target.part" >&2; return 1; }
        mv -- "$target.part" "$target"
    else
        verify "$target" "$sha" || { echo "SHA-256 mismatch: $target" >&2; return 1; }
    fi
}

case ${1:-} in
prepare)
    mkdir -p -- "$root"
    exec 9>"$root/prepare.lock"
    flock -n 9 || { echo 'Inkling preparation is already running.' >&2; exit 1; }
    fetch "$root/$asset" "$release/$asset" 78ffa8d39ee0e54108a33b9f81affca3748e4e1d079d7d8b03368ab6986c6c76
    fetch "$root/cudart-$asset" "$release/cudart-$asset" 73bd842d8d178f2ad7a8053eb218a94e0ba9e991965584d0b7af9135cde2d7c6
    mkdir -p -- "$runtime"
    for archive in "$root/$asset" "$root/cudart-$asset"; do
        tar -xf "$archive" -C "$runtime"
    done
    server=$(find "$runtime" -type f -name llama-server -print -quit)
    [[ -n $server && -x $server ]] || { echo 'llama-server was not found in the release.' >&2; exit 1; }
    find "$runtime" -type f -name '*.so*' -printf '%h\n' | sort -u | paste -sd: > "$root/lib-path"
    printf '%s\n' "$server" > "$root/server-path"
    LD_LIBRARY_PATH="$(<"$root/lib-path")" "$server" --version
    fetch "$model" "$model_url" "$model_sha"
    fetch "$projector" "$projector_url" "$projector_sha"
    echo "Verified: $model and $projector"
    ;;
register)
    [[ $# == 2 && -d $2 ]] || { echo 'Provide the existing KeeFerence configs directory.' >&2; exit 2; }
    server=$(<"$root/server-path")
    [[ -x $server ]] || { echo 'Run prepare first.' >&2; exit 1; }
    verify "$model" "$model_sha" || { echo 'Missing or invalid Mainline_Support GGUF.' >&2; exit 1; }
    verify "$projector" "$projector_sha" || { echo 'Missing or invalid vision projector.' >&2; exit 1; }
    python3 - "$2" "$root" "$model" "$server" "$projector" <<'PY'
import json, os, sys
from pathlib import Path

configs, root, model, server, projector = (Path(p).resolve() for p in sys.argv[1:])
target = configs / 'keefer-inkling-2-mini.json'
cfg = {
    'model_name': 'inkling-2-mini', 'display_name': 'Inkling 2 Mini (UD-Q8_K_XL)',
    'aliases': ['Inkling-2-Mini-UD-Q8_K_XL'], 'arch': 'inkling2_loop', 'runtime': 'inkling-llama',
    'exe': str(server), 'args': ['--model', str(model)], 'cwd': str(root),
    'lib_dirs': (root / 'lib-path').read_text().strip().split(os.pathsep),
    'inkling_cuda_devices': ['0', '1'], 'inkling_mmproj': str(projector),
}
# Publish a complete config atomically without replacing an existing card.
tmp = target.with_name(f'.{target.name}.{os.getpid()}.tmp')
try:
    with tmp.open('x') as f:
        os.chmod(tmp, 0o600)
        json.dump(cfg, f, indent=2)
        f.write('\n')
    os.link(tmp, target)
finally:
    tmp.unlink(missing_ok=True)
print(target)
PY
    ;;
smoke)
    [[ -r $root/server-path && -r $root/lib-path && -r $model ]] || { echo 'Run prepare first.' >&2; exit 1; }
    # Select the two NVIDIA devices by UUID, not by ambiguous CUDA ordinals.
    mapfile -t cards < <(nvidia-smi --query-gpu=uuid,memory.free --format=csv,noheader,nounits)
    if ((${#cards[@]} != 2)); then echo 'Expected exactly two visible physical GPUs.' >&2; exit 1; fi
    IFS=, read -r gpu0 free0 <<< "${cards[0]}"
    IFS=, read -r gpu1 free1 <<< "${cards[1]}"
    if ((free0 < 18000 || free1 < 12000)); then
        echo "Not enough idle VRAM for the dual-GPU smoke test (free: $free0 / $free1 MiB). No service was stopped." >&2
        exit 1
    fi
    verify "$model" "$model_sha" || { echo 'Model SHA-256 mismatch.' >&2; exit 1; }
    export CUDA_VISIBLE_DEVICES="$gpu0,$gpu1"
    export LD_LIBRARY_PATH="$(<"$root/lib-path")"
    work=$(mktemp -d "$root/smoke.XXXXXX")
    port=${INKLING_LAB_PORT:-18183}
    if curl -sS -o /dev/null --max-time 2 "http://127.0.0.1:$port/health" 2>/dev/null; then
        echo "Port $port is in use." >&2; exit 1
    fi
    "$(<"$root/server-path")" --host 127.0.0.1 --port "$port" --alias inkling-2-mini \
        --model "$model" --device CUDA0,CUDA1 --split-mode layer --tensor-split 40,60 \
        --n-gpu-layers all --fit off --ctx-size 4096 --parallel 1 --batch-size 128 --ubatch-size 128 \
        --flash-attn off --jinja --verbosity 5 >"$work/server.log" 2>&1 &
    pid=$!
    trap 'kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true' EXIT
    echo "Smoke log: $work/server.log"
    ready=false
    for ((i=0; i<180; i++)); do
        kill -0 "$pid" 2>/dev/null || break
        if curl -fsS --max-time 2 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then ready=true; break; fi
        sleep 2
    done
    if [[ $ready != true ]]; then tail -60 "$work/server.log" >&2; exit 1; fi
    for i in 0 1; do
        grep -E "CUDA$i[[:space:]]+model buffer size[[:space:]]*=[[:space:]]*[1-9][0-9]{2,}" "$work/server.log"
    done
    nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv,noheader,nounits >"$work/gpu.csv"
    for gpu in "$gpu0" "$gpu1"; do
        awk -F ', *' -v p="$pid" -v gpu="$gpu" '$1 == p && $2 == gpu && $3 >= 100 { print; found=1 } END { exit !found }' "$work/gpu.csv"
    done
    curl -fsS --max-time 120 -H 'Content-Type: application/json' --data \
        '{"model":"inkling-2-mini","messages":[{"role":"user","content":"Reply with only the word PONG."}],"temperature":0,"max_tokens":64,"chat_template_kwargs":{"reasoning_effort":"none"}}' \
        "http://127.0.0.1:$port/v1/chat/completions" >"$work/reply.json"
    python3 - "$work/reply.json" <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    text = json.load(f)['choices'][0]['message'].get('content', '').strip()
if text.rstrip('.').upper() != 'PONG':
    raise SystemExit(f'Unexpected smoke response: {text!r}')
print(text)
PY
    ;;
*) echo "Usage: bash $0 {prepare|smoke|register CONFIGS_DIR}" >&2; exit 2 ;;
esac
