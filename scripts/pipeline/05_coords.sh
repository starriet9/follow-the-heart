#!/usr/bin/env bash
# Stage 05: coordinate-convention check of the base model on synthetic rectangles at the study's
# input sizes (scripts/coords_check.py), before zero-shot inference.
# Writes run/out/coords_synthetic.json (to be copied to results/coords_synthetic.json).
set -euo pipefail
# shellcheck source=scripts/pipeline/lib.sh
source "$(dirname "$0")/lib.sh"

body() {
  "$PY" -I scripts/coords_check.py all --model "$(model_path)" --work "$RUN/coords" \
    --out "$RUN/out/coords_synthetic.json"
}
stage coords body
