#!/usr/bin/env bash
# Stage 15 (pod 1): validation analysis and gates on the GPU machine, right after the runs
# (35_analyze_val.sh with this run's outputs and main recipe). A failed gate does not fail the
# stage; the gate output is in run/out/analysis_val_gates.txt.
set -euo pipefail
# shellcheck source=scripts/pipeline/lib.sh
source "$(dirname "$0")/lib.sh"

body() {
  # complete inputs only: the main-recipe decision and both main-length inference stages
  [ -f "$RUN/out/main_recipe.json" ] || { echo "main_recipe.json missing: no analysis"; exit 1; }
  for e in 3 6; do
    is_done "infer_vlm_a_ep${e}_val" || { echo "inference of epoch $e not done: no analysis"; exit 1; }
  done
  FTH_PY="$PY" FTH_MAIN_RECIPE="$RUN/out/main_recipe.json" \
    bash scripts/pipeline/35_analyze_val.sh "$RUN/out" "$RUN/out/analysis_val" \
    > "$RUN/out/analysis_val_gates.txt" 2>&1 || true
  cat "$RUN/out/analysis_val_gates.txt"
  [ -f "$RUN/out/analysis_val/metrics.json" ]
}
stage analyze_val body
