#!/usr/bin/env bash
# Stage 44 (session 2): display-only clips (A4C, ImageQuality Good, usable half-sequences) for the
# GIF, prepared after the primary inference. Non-fatal for the session: run_session2.sh continues
# if it fails and the clip inference jobs are then skipped.
set -euo pipefail
# shellcheck source=scripts/pipeline/lib.sh
source "$(dirname "$0")/lib.sh"
refuse_in_rehearsal
require_unsealed

body() {
  "$PY" -I scripts/prep_clips.py --split test
  mkdir -p "$RUN/out/derived"
  cp data/derived/clips_meta_test.json "$RUN/out/derived/"
}
stage test_clips_prep body
