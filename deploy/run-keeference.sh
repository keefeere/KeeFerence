#!/bin/sh
set -eu
# Settings come from the environment (see deploy/keeference.env.example); the systemd unit
# loads ~/.config/keeference/env. KEEFERENCE_HOME defaults to this checkout.
K="${KEEFERENCE_HOME:-$(cd "$(dirname "$0")/.." && pwd)}"
# KeeFerence has its own pinned interpreter/dependencies; never depend on the
# system-python symlink or another project's venv after an OS upgrade.
PY="$K/.venv/bin/python"
if [ ! -x "$PY" ] || ! "$PY" -c 'import jinja2, regex' >/dev/null 2>&1; then
  echo 'KeeFerence .venv is missing or incomplete; recreate it with Python 3.14 and engine/xolotl/requirements.txt' >&2
  exit 1
fi
# Optional pip CUDA toolkit (…/site-packages/nvidia/cu13) for a shared-runtime engine build.
if [ -n "${KEEFERENCE_CUDA_DIR:-}" ]; then
  export LD_LIBRARY_PATH="$KEEFERENCE_CUDA_DIR/lib64:$KEEFERENCE_CUDA_DIR/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
KEYS=""
# The front token, plus any extra key files (colon-separated) whose keys should also be accepted.
OLD_IFS=$IFS; IFS=:
set -- "${KEEFERENCE_TOKEN_FILE:-$HOME/.config/keeference/front-token.txt}" ${KEEFERENCE_KEY_FILES:-}
IFS=$OLD_IFS
for f in "$@"; do
  if [ -r "$f" ]; then
    k=$(tr -d '\r\n ' < "$f")
    if [ -n "$k" ]; then
      KEYS="${KEYS:+$KEYS,}$k"
    fi
  fi
done
[ -n "$KEYS" ] || { echo 'KeeFerence API key is empty' >&2; exit 1; }
export STRATA_API_KEY="$KEYS"
# Engine stderr powers the conversation-cache monitor. The server rotates it
# at 10 MiB, retaining three old files; explicit per-model logs still win.
export KEEFERENCE_ENGINE_LOG="${XDG_STATE_HOME:-$HOME/.local/state}/keeference/engine.log"
# A server profile is not a model: the UI must start even when every model,
# tokenizer, pack or vision sidecar has been removed or is still downloading.
# Create once; never overwrite user-owned runtime settings.
SERVER_CONFIG="$K/configs/keeference-server.json"
if [ ! -e "$SERVER_CONFIG" ]; then
  "$PY" - "$K" "$SERVER_CONFIG" <<'PY'
import json, os, pathlib, sys
root, target = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
# KEEFERENCE_BASE_CONFIG: an existing model card to take exe/GPU/library settings from.
base_path = os.environ.get('KEEFERENCE_BASE_CONFIG')
try:
    base = json.loads(pathlib.Path(base_path).read_text(encoding='utf-8-sig')) if base_path else {}
except (OSError, ValueError):
    base = {}
hosts = [h.strip() for h in os.environ.get('KEEFERENCE_ALLOWED_HOSTS', 'localhost,127.0.0.1').split(',') if h.strip()]
config = {k: base[k] for k in ('exe', 'cwd', 'gpu', 'gpus_asked', 'lib_dirs', 'allowed_hosts', 'backend') if k in base}
config.setdefault('exe', os.environ.get('KEEFERENCE_ENGINE_EXE') or str(root / 'engine/xolotl/build/strata'))
config.setdefault('cwd', str(root / 'engine/xolotl'))
config.setdefault('allowed_hosts', hosts)
config.update(args=[], model_name='keeference-unloaded', switch_on_request=True,
              keeference_empty_start=True, open_browser=False)
target.parent.mkdir(parents=True, exist_ok=True)
try:
    fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
except FileExistsError:
    pass
else:
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2)
        f.write('\n')
PY
fi
# Loopback by default. Set KEEFERENCE_BIND_HOST=0.0.0.0 only on a trusted LAN: the API key is the only guard.
cd "$K/engine/xolotl"
exec "$PY" "$K/engine/xolotl/serve/server.py" --engine strata --config "$SERVER_CONFIG" --lazy \
  --host "${KEEFERENCE_BIND_HOST:-127.0.0.1}" --port "${KEEFERENCE_PORT:-9945}"
