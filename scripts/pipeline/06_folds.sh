#!/usr/bin/env bash
# Stage 06: cross-validation folds over the 400 training patients (scripts/prep_folds.py):
# LLaMA-Factory datasets camus_A_fold<k>, held-out query files, per-fold priors, folds.json.
set -euo pipefail
# shellcheck source=scripts/pipeline/lib.sh
source "$(dirname "$0")/lib.sh"

body() {
  "$PY" -I scripts/prep_folds.py
  mkdir -p "$RUN/out/folds"
  cp data/derived/folds.json data/derived/prior_fold*.json "$RUN/out/folds/"
}
stage folds body
