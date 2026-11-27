#!/usr/bin/env bash
# Stage 16 (optional item 'mergecheck'): merged vs unmerged LoRA on 200 fixed validation queries
# of VLM-A seed 0 at the main recipe (scripts/mergecheck.py) -> run/out/mergecheck.json.
# Needs run/out/main_recipe.json (stage 14) and the adapter of that epoch.
set -euo pipefail
# shellcheck source=scripts/pipeline/lib.sh
source "$(dirname "$0")/lib.sh"

body() {
  local e ad
  e=$("$PY" -I -c 'import json; print(int(json.load(open("run/out/main_recipe.json"))["main_epochs"]))')
  ad="$RUN/vlm/$("$PY" -I scripts/pipeline/lf_runs.py checkpoint vlm_a_seed0 "$e")"
  [ -f "$ad/adapter_model.safetensors" ] || { echo "missing adapter $ad"; exit 1; }
  "$PY" -I scripts/mergecheck.py --model "$(model_path)" --adapter "$ad" --out "$RUN/out/mergecheck.json"
}
stage mergecheck body
