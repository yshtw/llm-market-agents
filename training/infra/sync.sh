#!/usr/bin/env bash
# Move code to the GPU box and results back. The local repo is the source of truth.
#   training/infra/sync.sh push [--dry-run]                  repo -> gpubox:bazaar/
#   training/infra/sync.sh pull [--all] [--dest DIR] [--dry-run]
#                         finished jobs' folders (~/bazaar_runs/jobs/<id>_<name>/) -> results/gpubox/
# push uses --delete, but excluded paths are never deleted on the remote (no
# --delete-excluded): the reference LoRA weights downloaded there (agents/_ta/*/checkpoint/
# *.safetensors), the remote results/ and logs/, caches. The local .env (API keys) is never
# sent. pull skips files over $GPUQ_PULL_MAX (default 50m) unless --all.
set -euo pipefail
HOST=${GPUQ_HOST:-gpubox}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
DRY=()
EXCLUDES=(
  --exclude=.git --exclude=results --exclude=logs --exclude='.venv*' --exclude=__pycache__
  --exclude=.DS_Store --exclude=.cache --exclude=.pytest_cache --exclude='*.egg-info'
  --exclude=/.env
  --exclude='/agents/_ta/*/checkpoint/*.safetensors'
  --exclude='/agents/final/*/checkpoint/*'
  --exclude='/agents/_v*/*/checkpoint/*'
)
action=${1:-}; [ $# -gt 0 ] && shift
case "$action" in
  push)
    for a in "$@"; do
      case "$a" in --dry-run) DRY=(--dry-run --itemize-changes) ;; *) echo "push: unknown $a" >&2; exit 2 ;; esac
    done
    rsync -az --delete ${DRY[@]+"${DRY[@]}"} "${EXCLUDES[@]}" "$REPO/" "${GPUQ_PUSH_TARGET:-$HOST:bazaar/}"
    ;;
  pull)
    DEST=$REPO/results/gpubox; SIZE=(--max-size="${GPUQ_PULL_MAX:-50m}")
    while [ $# -gt 0 ]; do
      case "$1" in
        --all) SIZE=() ;;
        --dry-run) DRY=(--dry-run --itemize-changes) ;;
        --dest) DEST=$2; shift ;;
        *) echo "pull: unknown $1" >&2; exit 2 ;;
      esac
      shift
    done
    list=$(mktemp)
    trap 'rm -f "$list"' EXIT
    ssh "$HOST" '/usr/bin/python3 "$HOME/bazaar/training/infra/gpuq.py" list --state done,failed,cancelled' \
      | cut -f3 > "$list"
    if [ ! -s "$list" ]; then echo "no finished jobs"; exit 0; fi
    mkdir -p "$DEST"
    rsync -az -r ${DRY[@]+"${DRY[@]}"} ${SIZE[@]+"${SIZE[@]}"} --files-from="$list" \
      "$HOST:bazaar_runs/jobs/" "$DEST/"
    echo "pulled $(wc -l < "$list" | tr -d ' ') finished job folder(s) into $DEST" \
      "${SIZE[@]+(files over ${GPUQ_PULL_MAX:-50m} skipped; --all to include them)}"
    ;;
  *) sed -n '2,10p' "$0"; exit 2 ;;
esac
