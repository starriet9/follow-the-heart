#!/usr/bin/env bash
# Stage 02: frame index, prior (must equal the committed results/prior_train.json), prepared data
# (images, queries, LLaMA-Factory datasets with absolute image paths on this machine, detector and
# segmentation arrays), and content hashes for comparison with the reference machine.
set -euo pipefail
# shellcheck source=scripts/pipeline/lib.sh
source "$(dirname "$0")/lib.sh"

body() {
  "$PY" -I scripts/build_index.py --split train val
  "$PY" -I scripts/fit_prior.py --out "$RUN/out/prior_train.json"
  "$PY" -I scripts/pipeline/compare_json.py results/prior_train.json "$RUN/out/prior_train.json"
  "$PY" -I scripts/prep_data.py --split train val --abs-root "$REPO/data/prep"
  cp data/prep/prep_report.json "$RUN/out/prep_report.json"
  "$PY" -I scripts/pipeline/hash_prep.py --prep data/prep --derived data/derived \
    --expected scripts/pipeline/expected_prep_hashes.json --out "$RUN/out/prep_hashes.json"
}
stage prep body
