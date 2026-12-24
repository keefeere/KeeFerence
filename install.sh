#!/bin/sh
# KeeFerence installer for Linux x86_64 with an NVIDIA card.
#
#   curl -fsSL https://raw.githubusercontent.com/keefeere/KeeFerence/main/install.sh | sh
#
# What it does: checks the prerequisites (Linux, NVIDIA driver, git, Python >= 3.10 with venv), clones or updates the
# source into ${XDG_DATA_HOME:-~/.local/share}/keeference/src, makes a virtualenv there and installs the server's
# Python packages, creates an API key and a settings file in ~/.config/keeference (existing ones are kept), builds
# the engine from source when a CUDA toolkit is present, and writes the `keeference` command into ~/.local/bin.
# Nothing is installed system-wide and sudo is never used. Safe to re-run: an existing install is updated in place.
#
# There are no prebuilt binaries. Building the engine needs the CUDA toolkit (nvcc) and takes a while (about half an
# hour on four cores). Without the toolkit the server and its web page still install; build later: keeference build
#
# Environment overrides:
#   KEEFERENCE_REPO_URL      git URL to clone (default https://github.com/keefeere/KeeFerence.git)
#   KEEFERENCE_REF           branch or tag (default main)
#   KEEFERENCE_SRC           source checkout directory (default ${XDG_DATA_HOME:-~/.local/share}/keeference/src)
#   KEEFERENCE_BIN_DIR       launcher directory (default ~/.local/bin)
#   KEEFERENCE_NO_UPDATE     1: use KEEFERENCE_SRC as it is, do not clone or fetch
#   KEEFERENCE_NO_BUILD      1: do not build the engine now
#   KEEFERENCE_NO_GPU_CHECK  1: do not require a working NVIDIA driver (for containers and tests)
#   CUDA_ROOT, CUDA_ARCHS    passed to deploy/build-engine.sh
set -eu

say() { printf 'keeference install: %s\n' "$*"; }
die() { printf 'keeference install: error: %s\n' "$*" >&2; exit 1; }
have() { command -v "$1" >/dev/null 2>&1; }

# --- prerequisites

os_name=$(uname -s 2>/dev/null || echo unknown)
[ "$os_name" = "Linux" ] || die "this installer is for Linux (found $os_name)"
arch=$(uname -m 2>/dev/null || echo unknown)
case "$arch" in
  x86_64|amd64) ;;
  *) die "x86_64 is required (found $arch)" ;;
esac

if [ "${KEEFERENCE_NO_GPU_CHECK:-0}" != "1" ]; then
  have nvidia-smi || die "NVIDIA driver not found (nvidia-smi is missing). Install the driver, reboot, then re-run this installer."
  nvidia-smi -L >/dev/null 2>&1 || die "nvidia-smi is installed but the NVIDIA driver is not working (check: nvidia-smi)"
fi
have git || die "git is required (Ubuntu/Debian: sudo apt install git; Fedora: sudo dnf install git)"
have python3 || die "python3 >= 3.10 is required (Ubuntu/Debian: sudo apt install python3 python3-venv python3-pip)"
python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null \
  || die "python3 >= 3.10 is required (found $(python3 --version 2>&1 || echo none))"
python3 -c 'import venv, ensurepip' 2>/dev/null \
  || die "Python venv/pip support is missing (Ubuntu/Debian: sudo apt install python3-venv python3-pip)"

# --- source checkout

XDG_DATA_HOME="${XDG_DATA_HOME:-$HOME/.local/share}"
SRC="${KEEFERENCE_SRC:-$XDG_DATA_HOME/keeference/src}"
REPO_URL="${KEEFERENCE_REPO_URL:-https://github.com/keefeere/KeeFerence.git}"
REF="${KEEFERENCE_REF:-main}"
BIN_DIR="${KEEFERENCE_BIN_DIR:-$HOME/.local/bin}"
CONF_DIR="$HOME/.config/keeference"
VENV="$SRC/.venv"

if [ "${KEEFERENCE_NO_UPDATE:-0}" = "1" ]; then
  [ -f "$SRC/deploy/run-keeference.sh" ] || die "$SRC is not a KeeFerence checkout"
  say "using $SRC as it is"
elif [ -d "$SRC/.git" ]; then
  say "updating $SRC ($REF) ..."
  git -C "$SRC" remote set-url origin "$REPO_URL" >/dev/null 2>&1 || true
  git -C "$SRC" fetch --depth 1 origin "$REF"
  git -C "$SRC" checkout -q -B "$REF" FETCH_HEAD
else
  [ ! -e "$SRC" ] || die "$SRC exists and is not a git checkout; move it away or set KEEFERENCE_SRC"
  say "cloning $REPO_URL ($REF) into $SRC ..."
  mkdir -p "$(dirname "$SRC")"
  git clone --depth 1 --branch "$REF" "$REPO_URL" "$SRC"
fi
SRC=$(cd "$SRC" && pwd)
VENV="$SRC/.venv"
case "$SRC" in *[[:space:]]*) die "the install path must not contain spaces: $SRC" ;; esac

# --- venv + Python packages

if [ -x "$VENV/bin/python" ] && ! "$VENV/bin/python" -m pip --version >/dev/null 2>&1; then
  rm -rf "$VENV"                      # left by a run that failed half-way
fi
if [ ! -x "$VENV/bin/python" ]; then
  say "creating Python virtualenv in $VENV ..."
  python3 -m venv "$VENV" || die "could not create the virtualenv (Debian/Ubuntu: sudo apt install python3-venv)"
fi
say "installing Python packages ..."
"$VENV/bin/python" -m pip install --disable-pip-version-check -q -r "$SRC/engine/xolotl/requirements.txt" \
  || die "pip install failed; retry: $VENV/bin/python -m pip install -r $SRC/engine/xolotl/requirements.txt"

# --- API key and settings (never overwritten)

mkdir -p "$CONF_DIR"
chmod 700 "$CONF_DIR"
TOKEN_FILE="$CONF_DIR/front-token.txt"
if [ ! -s "$TOKEN_FILE" ]; then
  ( umask 077; "$VENV/bin/python" -c 'import secrets; print(secrets.token_hex(24))' > "$TOKEN_FILE" )
  say "created an API key in $TOKEN_FILE"
fi
ENV_FILE="$CONF_DIR/env"
if [ ! -e "$ENV_FILE" ]; then
  ( umask 077
    { printf '# KeeFerence settings; every option is described in %s\n' "$SRC/deploy/keeference.env.example"
      printf 'KEEFERENCE_HOME=%s\n' "$SRC"
    } > "$ENV_FILE" )
  say "wrote $ENV_FILE"
fi

# --- the keeference command

mkdir -p "$BIN_DIR"
cat > "$BIN_DIR/keeference" <<LAUNCHER
#!/bin/sh
# keeference: written by install.sh (source checkout: $SRC)
K="$SRC"
ENV_FILE="\$HOME/.config/keeference/env"
if [ -r "\$ENV_FILE" ]; then set -a; . "\$ENV_FILE"; set +a; fi
KEEFERENCE_HOME="\${KEEFERENCE_HOME:-\$K}"; export KEEFERENCE_HOME
case "\${1:-start}" in
  start)   exec sh "\$K/deploy/run-keeference.sh" ;;
  build)   shift; exec bash "\$K/deploy/build-engine.sh" "\$@" ;;
  update)  KEEFERENCE_SRC="\$K" exec sh "\$K/install.sh" ;;
  key)     cat "\${KEEFERENCE_TOKEN_FILE:-\$HOME/.config/keeference/front-token.txt}" ;;
  service) mkdir -p "\$HOME/.config/systemd/user"
           cp "\$K/deploy/keeference.service" "\$HOME/.config/systemd/user/keeference.service"
           systemctl --user daemon-reload && systemctl --user enable --now keeference.service
           systemctl --user --no-pager status keeference.service | head -5 ;;
  *)       echo "usage: keeference [start | build [TARGET] | update | key | service]"
           echo "  start    run the server in this terminal (default)"
           echo "  build    build an engine from source: strata (default) or xolotl-inkling"
           echo "  update   fetch the latest source and Python packages, rebuild the engine"
           echo "  key      print the API key"
           echo "  service  install and start the systemd user unit"
           exit 2 ;;
esac
LAUNCHER
chmod +x "$BIN_DIR/keeference"
say "wrote $BIN_DIR/keeference"
case ":${PATH:-}:" in
  *":$BIN_DIR:"*) ;;
  *) say "note: $BIN_DIR is not on your PATH. Add to ~/.profile:  export PATH=\"$BIN_DIR:\$PATH\"" ;;
esac

# --- the engine

built=0
if [ "${KEEFERENCE_NO_BUILD:-0}" = "1" ]; then
  say "engine build skipped (KEEFERENCE_NO_BUILD=1)"
elif ! have bash; then
  say "bash is missing: the engine was not built"
elif have nvcc || [ -x "${CUDA_ROOT:-/usr/local/cuda}/bin/nvcc" ] || [ -x /opt/cuda/bin/nvcc ]; then
  say "building the engine (this takes a while) ..."
  if bash "$SRC/deploy/build-engine.sh" strata; then built=1; else say "the engine build failed; fix the cause and run: keeference build"; fi
else
  say "the CUDA toolkit (nvcc) was not found, so the engine was not built."
  say "  Install CUDA 12.x or 13.x from https://developer.nvidia.com/cuda-downloads, then run: keeference build"
fi

say "installed."
[ "$built" = 1 ] || say "  the web page works now; models can be downloaded, but none can run until the engine is built"
say "  start:    keeference            (then open http://127.0.0.1:9945/ and enter the key)"
say "  API key:  keeference key"
say "  service:  keeference service    (systemd user unit)"
say "  settings: $ENV_FILE"
