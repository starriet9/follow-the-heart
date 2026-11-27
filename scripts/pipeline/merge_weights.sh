#!/usr/bin/env bash
# Merge the weights fetched from several session-1 pods (run_s1/<pod>/weights) into one tree
# (default run_s1/weights_all), refusing a file that exists in two pods with different contents.
# Folders named vlm/vlm_vlm_* (stale duplicates of an earlier stage-naming bug) are ignored and
# printed.
# Usage: bash scripts/pipeline/merge_weights.sh [OUT] [SRC_GLOB]
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO"
out="${1:-run_s1/weights_all}"; glob="${2:-run_s1/*/weights}"
mkdir -p "$out"
n=0
for src in $glob; do
  [ -d "$src" ] || continue
  while IFS= read -r -d '' f; do
    rel="${f#"$src"/}"
    case "$rel" in
      WEIGHTS_SHA256SUMS) continue;;
      vlm/vlm_vlm_*) # stale duplicates left by an earlier stage-naming bug: never merged
        d0="${rel#vlm/}"; d0="${d0%%/*}"
        grep -qx "$src/vlm/$d0" <<< "${ignored:-}" || { echo "ignored stale folder: $src/vlm/$d0"; ignored="${ignored:-}$src/vlm/$d0"$'\n'; }
        continue;;
    esac
    if [ -f "$out/$rel" ]; then
      cmp -s "$f" "$out/$rel" || { echo "conflict: $rel differs between pods"; exit 1; }
    else
      mkdir -p "$(dirname "$out/$rel")"; cp -p "$f" "$out/$rel"; n=$((n + 1))
    fi
  done < <(find "$src" -type f -print0)
done
echo "merged $n files into $out"
