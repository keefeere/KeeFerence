#!/usr/bin/env bash
# Copy the git-tracked KeeFerence files to a remote GPU host without breaking permissions.
#
# The remote copy is an rsync target, not a git clone, so it drifts silently. `rsync -a`
# (implied -p) would also reset 0600 files to 0644, which matters for configs/generated/*.json:
# they hold live paths to packs and model files on that host.
#
#   ./deploy/sync-remote.sh HOST [REMOTE_PATH]           # copy
#   ./deploy/sync-remote.sh --check HOST [REMOTE_PATH]   # only compare hashes, copy nothing
#
# HOST is an ssh destination; REMOTE_PATH is relative to the remote home (default: KeeFerence).
# Both can also come from KEEFERENCE_SYNC_HOST and KEEFERENCE_SYNC_PATH.
#
# Do NOT use --delete here: configs/generated/, logs/ and local edits that are not in git live
# in the same directory. Everything under configs/ is runtime-owned: missing files are copied
# once, existing ones are never overwritten. --check compares code only, not live configs.
set -euo pipefail

CHECK=0
if [ "${1:-}" = "--check" ]; then
  CHECK=1
  shift
fi
HOST="${1:-${KEEFERENCE_SYNC_HOST:-}}"
DST_PATH="${2:-${KEEFERENCE_SYNC_PATH:-KeeFerence}}"
if [ -z "$HOST" ]; then
  echo "usage: $0 [--check] HOST [REMOTE_PATH]  (or set KEEFERENCE_SYNC_HOST)" >&2
  exit 2
fi

SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

mapfile -d '' -t ALL_FILES < <(cd "$SRC" && git ls-files -z)
FILES=()
CONFIGS=()
for file in "${ALL_FILES[@]}"; do
  case "$file" in
    configs/*) CONFIGS+=("$file") ;;
    *) FILES+=("$file") ;;
  esac
done
if [ "${#FILES[@]}" -eq 0 ]; then
  echo "the repository is empty or git is not initialised" >&2
  exit 1
fi

sum_local=$(cd "$SRC" && printf '%s\0' "${FILES[@]}" | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1)

if [ "$CHECK" = 1 ]; then
  sum_remote=$(printf '%s\0' "${FILES[@]}" | LC_ALL=C sort -z | ssh "$HOST" "cd ~/$DST_PATH && xargs -0 sha256sum | sha256sum | cut -d' ' -f1" || echo none)
  echo "local : $sum_local"
  echo "remote: $sum_remote"
  echo "configs/: excluded from the comparison, owned by the remote host"
  if [ "$sum_local" = "$sum_remote" ]; then
    echo "identical"
  else
    echo "DIFFERENT: a sync is needed"
    exit 1
  fi
  exit 0
fi

ssh "$HOST" "mkdir -p -m 700 ~/$DST_PATH ~/$DST_PATH/configs"
# --no-perms + an explicit --chmod: otherwise `rsync -a` (implied -p) carries the local modes
# over. rsync classes: D (directory), F (file); an absolute mode is written without "=".
printf '%s\0' "${FILES[@]}" | rsync -a --no-perms --chmod=D700,F600 --from0 --files-from=- "$SRC/" "$HOST:$DST_PATH/"
if [ "${#CONFIGS[@]}" -gt 0 ]; then
  printf '%s\0' "${CONFIGS[@]}" | rsync -a --ignore-existing --no-perms --chmod=D700,F600 --from0 --files-from=- "$SRC/" "$HOST:$DST_PATH/"
fi
ssh "$HOST" "chmod 700 ~/$DST_PATH/deploy/*.sh"
echo "copied ${#FILES[@]} code files to $HOST:~/$DST_PATH; existing configs/ kept"
echo "next: ssh $HOST 'cd ~/$DST_PATH && .venv/bin/python -m unittest discover -s tests -p \"test_hybrid*.py\"'"
