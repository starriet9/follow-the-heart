#!/usr/bin/env bash
# Stage 14: main-recipe rule on validation (scripts/pipeline/choose_main_recipe.py) from the
# VLM-A seed 0 predictions at epochs 3 and 6. Writes run/out/main_recipe.json (to be committed as
# results/main_recipe.json before the freeze).
set -euo pipefail
# shellcheck source=scripts/pipeline/lib.sh
source "$(dirname "$0")/lib.sh"

body() {
  # both inference stages must be complete (an interrupted file would be incomplete)
  for e in 3 6; do
    is_done "infer_vlm_a_ep${e}_val" || { echo "inference of epoch $e not done: no decision"; exit 1; }
  done
  "$PY" -I scripts/pipeline/choose_main_recipe.py --ep3 "$RUN/out/preds/vlm_a_ep3_val.jsonl" \
    --ep6 "$RUN/out/preds/vlm_a_ep6_val.jsonl" --out "$RUN/out/main_recipe.json"
}
stage choose_main body
