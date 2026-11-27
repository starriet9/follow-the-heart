#!/usr/bin/env bash
# Stage 41 (session 2): test frame index, prepared test data (images, queries incl. warps, warp
# truth, detector and segmentation arrays; no query or warp for a structure the reference lacks)
# and the LA-mask frame count for the PRESPEC check (reported, never fatal). The display-only
# clips are prepared later by 44_test_clips_prep.sh (non-fatal).
set -euo pipefail
# shellcheck source=scripts/pipeline/lib.sh
source "$(dirname "$0")/lib.sh"
refuse_in_rehearsal
require_unsealed

body() {
  "$PY" -I scripts/build_index.py --split test
  "$PY" -I scripts/prep_data.py --split test
  mkdir -p "$RUN/out/derived"
  "$PY" -I scripts/pipeline/la_count.py --index data/derived/index_test.json \
    --out "$RUN/out/la_count_test.json"
  cp data/derived/index_test.json data/derived/warp_truth_test.json "$RUN/out/derived/"
  cp data/prep/prep_report.json "$RUN/out/prep_report_test.json"
}
stage test_prep body
