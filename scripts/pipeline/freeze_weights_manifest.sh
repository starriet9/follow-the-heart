#!/usr/bin/env bash
# Write weights.sha256 (repository root) at the freeze: the sha256 of every weight file used in the
# test run (arms of arms.tsv with test = yes, and optional arms when present) under WEIGHTS_DIR
# (default
# run_s1/weights_all, made by merge_weights.sh from the pods' run_s1/<pod>/weights).
# Paths in the manifest are relative to the weights root (run/weights on the GPU machine).
# The required arms (vlm_a_ep3, vlm_a_ep6, detector, unet; check_required_arms.py) must be
# complete (a VLM arm: adapter_config.json and adapter_model.safetensors), otherwise nothing is
# written and the script exits 1. Folders named vlm_vlm_* (stale duplicates of an earlier
# naming bug) are ignored and listed.
# The pre-flight references (PRESPEC section 3) are listed too: the session-1 validation
# predictions of vlm_a_ep3, vlm_a_ep6, detector and unet (<stem>_val.jsonl of arms.tsv) from
# FTH_PREFLIGHT_REF_DIR (default run_s1/pod1/out/preds) are copied to WEIGHTS_DIR/preflight_ref/
# (an existing copy must be identical) and uploaded with the weights; a missing one stops the
# script. They are never put in git.
# Usage: bash scripts/pipeline/freeze_weights_manifest.sh [WEIGHTS_DIR] [OUT]
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO"
src="${1:-run_s1/weights_all}"; out="${2:-weights.sha256}"
[ -d "$src" ] || { echo "no weights directory $src"; exit 1; }
tmp="$(mktemp)"
trap 'rm -f "$tmp"' EXIT
PY="${FTH_PY:-$( [ -x .venv/bin/python ] && echo .venv/bin/python || echo python3 )}"
if [ -d "$src/vlm" ]; then
  find "$src/vlm" -maxdepth 1 -type d -name 'vlm_vlm_*' -printf 'ignored stale folder: %p\n' >&2
fi
grep -v '^#' scripts/pipeline/arms.tsv | grep -v '^[[:space:]]*$' | awk -F'\t' '$6 == "yes" || $6 == "optional" { print $3 }' | while read -r w; do
  [ "$w" = - ] && continue
  if [ -d "$src/$w" ]; then
    for f in adapter_model.safetensors adapter_config.json; do
      [ -f "$src/$w/$f" ] && (cd "$src" && sha256sum "$w/$f") >> "$tmp"
    done
  elif [ -f "$src/$w" ]; then
    (cd "$src" && sha256sum "$w") >> "$tmp"
  else
    echo "absent (arm skipped): $w" >&2
  fi
done
refsrc="${FTH_PREFLIGHT_REF_DIR:-run_s1/pod1/out/preds}"
mkdir -p "$src/preflight_ref"
for arm in vlm_a_ep3 vlm_a_ep6 detector unet; do
  stem=$(grep -v '^#' scripts/pipeline/arms.tsv | awk -v a="$arm" -F'\t' '$1 == a { print $4 }')
  f="${stem}_val.jsonl"
  [ -f "$refsrc/$f" ] || { echo "nothing written: pre-flight reference $refsrc/$f missing"; exit 1; }
  if [ -f "$src/preflight_ref/$f" ]; then
    cmp -s "$refsrc/$f" "$src/preflight_ref/$f" \
      || { echo "nothing written: $src/preflight_ref/$f differs from $refsrc/$f"; exit 1; }
  else
    cp "$refsrc/$f" "$src/preflight_ref/$f"
  fi
  (cd "$src" && sha256sum "preflight_ref/$f") >> "$tmp"
done
LC_ALL=C sort -k2 "$tmp" -o "$tmp"
"$PY" -I scripts/pipeline/check_required_arms.py --manifest "$tmp" --weights "$src" \
  || { echo "nothing written: required arms incomplete"; exit 1; }
cp "$tmp" "$out"
echo "wrote $out: $(wc -l < "$out") files"
