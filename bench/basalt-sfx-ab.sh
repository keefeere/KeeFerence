#!/usr/bin/env bash
# A/B of two engine arms on a GPU host: strata-base against strata-sfx (the suffix-drafter port from Basalt).
#
#   ./bench/basalt-sfx-ab.sh --dry-run          # only show the commands, run nothing
#   ./bench/basalt-sfx-ab.sh                    # the real ABBA (needs a free GPU window)
#   ./bench/basalt-sfx-ab.sh --suite serving-smoke --repeat 3 --arm-only sfx
#
# Run it ON the GPU host, from this checkout. Paths come from the environment:
#   SFX_ROOT   the isolated engine clone holding build-sfx/strata-{base,sfx} (required for a real run)
#   KF_ROOT    this checkout (default: the directory above this script)
#   MODEL_CFG  the model card configs/<cfg>.json to load (required)
#   KEEFERENCE_CUDA_DIR, KEEFERENCE_TOKEN_FILE, KEEFERENCE_KEY_FILES as in deploy/keeference.env.example
#
# What this is and what it is NOT:
#   - the arms are built from one source (Xolotl HEAD) in an isolated clone, see docs/BASALT-PORTS-041.md;
#     a live production binary is NOT compared here (it may be older than HEAD);
#   - ABBA ordering, so that temperature/neighbour drift does not turn into a "win";
#   - the script does NOT stop anyone else's inference: if the cards are busy, it stops itself.
set -euo pipefail

SFX_ROOT="${SFX_ROOT:-}"
KF_ROOT="${KF_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PY="$KF_ROOT/.venv/bin/python"
BASE_BIN="$SFX_ROOT/build-sfx/strata-base"
SFX_BIN="$SFX_ROOT/build-sfx/strata-sfx"
MODEL_CFG="${MODEL_CFG:-}"       # the file configs/<cfg>.json; the model name is read from it
SUITE="${SUITE:-serving-smoke}"
REPEAT="${REPEAT:-2}"
ARM_ONLY=""
GPU_FREE_LIMIT_MIB=2048          # a "free card" uses no more than this; background services take < 100 MiB
DRY=0

while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1; shift ;;
    --suite) SUITE="$2"; shift 2 ;;
    --repeat) REPEAT="$2"; shift 2 ;;
    --model-cfg) MODEL_CFG="$2"; shift 2 ;;
    --arm-only) ARM_ONLY="$2"; shift 2 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

run() {
  if [ "$DRY" = 1 ]; then printf 'DRY: %s\n' "$*"; return 0; fi
  "$@"
}

need() {
  if [ ! -e "$1" ]; then echo "missing: $1" >&2; exit 1; fi
}

if [ -z "$MODEL_CFG" ]; then echo "set MODEL_CFG or pass --model-cfg" >&2; exit 2; fi
if [ -z "$SFX_ROOT" ] && [ "$DRY" != 1 ]; then echo "set SFX_ROOT to the clone with build-sfx/strata-{base,sfx}" >&2; exit 2; fi
need "$PY"
need "$KF_ROOT/configs/keeference-server.json"
need "$KF_ROOT/configs/$MODEL_CFG.json"
MODEL=$("$PY" -c "import json,sys;print(json.load(open(sys.argv[1],encoding='utf-8-sig'))['model_name'])" "$KF_ROOT/configs/$MODEL_CFG.json")
if [ "$DRY" != 1 ]; then
  need "$BASE_BIN"
  need "$SFX_BIN"
fi

# The cards must be free: the standard protocol requires no GPU neighbours.
if [ "$DRY" != 1 ]; then
  busy=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
         | awk -F', ' '$2 > '"$GPU_FREE_LIMIT_MIB"' {print $1"="$2" MiB"}' | tr '\n' ' ')
  if [ -n "$busy" ]; then
    echo "GPU busy: $busy - this window belongs to production inference. Stop it first, then run the A/B." >&2
    nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader >&2 || true
    exit 1
  fi
fi

CUDA_LIB="${KEEFERENCE_CUDA_DIR:-}"
KEYS=""           # the engine accepts a comma-separated key list
FRONT=""          # the client bearer for the front: one token
OLD_IFS=$IFS; IFS=:
KEY_FILES=("${KEEFERENCE_TOKEN_FILE:-$HOME/.config/keeference/front-token.txt}" ${KEEFERENCE_KEY_FILES:-})
IFS=$OLD_IFS
for f in "${KEY_FILES[@]}"; do
  [ -r "$f" ] || continue
  k=$(tr -d '\r\n ' < "$f")
  [ -n "$k" ] || continue
  KEYS="${KEYS:+$KEYS,}$k"
  [ -n "$FRONT" ] || FRONT="$k"
done
if [ -z "$FRONT" ] && [ "$DRY" != 1 ]; then
  echo "no API key found (~/.config/keeference/front-token.txt) - serve will not start" >&2
  exit 1
fi

OUT="$KF_ROOT/bench/results/$(date -u +%Y-%m-%d)-sfx-ab-$(date -u +%H%M)"
ARMS="base sfx"
[ -n "$ARM_ONLY" ] && ARMS="$ARM_ONLY"

echo "A/B: model=$MODEL suite=$SUITE repeat=$REPEAT arms=[$ARMS] out=$OUT"
echo "base binary: $BASE_BIN"
echo "ported binary: $SFX_BIN"

cleanup() {
  if [ -n "${SRV_PID:-}" ]; then
    kill -TERM -"$SRV_PID" 2>/dev/null || true
    SRV_PID=""
  fi
}
trap cleanup EXIT INT TERM

start_arm() {           # $1 = base|sfx, $2 = port
  local arm="$1" port="$2" cfg="/tmp/keefer-ab-$arm-$port.json"
  run "$PY" - "$KF_ROOT" "$arm" "$port" "$cfg" "$BASE_BIN" "$SFX_BIN" "$MODEL_CFG" <<'PY'
import json, pathlib, sys
root, arm, port, cfg, base, sfx, model_cfg = sys.argv[1:8]
server = json.loads((pathlib.Path(root) / 'configs' / 'keeference-server.json').read_text(encoding='utf-8-sig'))
server['exe'] = {'base': base, 'sfx': sfx}[arm]
server['cwd'] = str(pathlib.Path(root) / 'engine' / 'xolotl')
server['switch_on_request'] = True
model_cfg_path = pathlib.Path(root) / 'configs' / f'{model_cfg}.json'
model_cfg_json = json.loads(model_cfg_path.read_text(encoding='utf-8-sig'))
server['model_name'] = model_cfg_json.get('model_name') or model_cfg
for key in ('exe', 'args', 'cwd', 'gpu', 'gpus_asked', 'lib_dirs', 'allowed_hosts', 'backend'):
    if key in model_cfg_json:
        server[key] = model_cfg_json[key]
server['exe'] = {'base': base, 'sfx': sfx}[arm]      # exe is the only difference between the arms
server['host'] = '127.0.0.1'
server['port'] = int(port)
hosts = server.get('allowed_hosts') or []
for h in ('127.0.0.1', 'localhost'):                 # the bench talks straight to loopback
    if h not in hosts:
        hosts.append(h)
server['allowed_hosts'] = hosts
server['open_browser'] = False
pathlib.Path(cfg).write_text(json.dumps(server, indent=2) + '\n', encoding='utf-8')
print(cfg)
PY
  [ "$DRY" = 1 ] && { echo "DRY: serve --config $cfg --port $port"; return 0; }
  LD_LIBRARY_PATH="${CUDA_LIB:+$CUDA_LIB/lib64:$CUDA_LIB/bin${LD_LIBRARY_PATH:+:}}${LD_LIBRARY_PATH:-}" \
    STRATA_API_KEY="$KEYS" \
    setsid "$PY" "$KF_ROOT/engine/xolotl/serve/server.py" --engine strata --config "$cfg" \
      --lazy --host 127.0.0.1 --port "$port" > "/tmp/keefer-ab-$arm-$port.log" 2>&1 &
  SRV_PID=$!
  for i in $(seq 1 60); do
    curl -fsS "http://127.0.0.1:$port/health" >/dev/null 2>&1 && return 0
    sleep 2
  done
  echo "serve on :$port gave no /health in 120 s - see /tmp/keefer-ab-$arm-$port.log" >&2
  return 1
}

stop_arm() {
  [ "$DRY" = 1 ] && return 0
  if [ -n "${SRV_PID:-}" ]; then kill -TERM -"$SRV_PID" 2>/dev/null || true; SRV_PID=""; fi
  sleep 5
}

bench_arm() {           # $1 = base|sfx, $2 = port
  local arm="$1" port="$2"
  run "$KF_ROOT/.venv/bin/python" "$KF_ROOT/engine/xolotl/strata.py" bench run \
    --url "http://127.0.0.1:$port" --suite "$SUITE" --condition "$arm" --repeat "$REPEAT" \
    --out "$OUT/$arm-$port" --skip-model-hash --output human
}

load_model() {          # lazy: the first request naming the model loads it
  local port="$1"
  if [ "$DRY" = 1 ]; then
    echo "DRY: POST /v1/chat/completions to :$port with model=$MODEL (bearer = the front token, not printed)"
    return 0
  fi
  curl -fsS -o /dev/null -X POST "http://127.0.0.1:$port/v1/chat/completions" \
    -H "Authorization: Bearer $FRONT" -H 'Content-Type: application/json' \
    -d "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"ok\"}],\"max_tokens\":8}"
}

run mkdir -p "$OUT"
# ABBA ordering: the second round runs in reverse, so background drift does not turn into a "win"
for round in 1 2; do
  if [ "$round" = 2 ]; then order="$(echo $ARMS | tr ' ' '\n' | tac | tr '\n' ' ')"; else order="$ARMS"; fi
  for arm in $order; do
    port=$((19946 + round))
    echo "== round $round, arm $arm, port $port"
    start_arm "$arm" "$port"
    load_model "$port"
    bench_arm "$arm" "$port"
    stop_arm
  done
done

echo "compare the arms: $OUT/<arm>-<port>/  (bar: the delta must exceed the box's noise floor, otherwise it is 'no measurable change')"
