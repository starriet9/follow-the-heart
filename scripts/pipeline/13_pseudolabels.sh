#!/usr/bin/env bash
# Stage 13: VLM-C training set. The 100-patient detector (seed 0) labels the clean training frames
# of training-list lines 100..399; camus_C = camus_B + those detector boxes; quality JSON.
set -euo pipefail
# shellcheck source=scripts/pipeline/lib.sh
source "$(dirname "$0")/lib.sh"
w="$RUN/weights/det_B100_seed0"

body() {
  [ -f "$w/model_last.pt" ]
  "$PY" -I scripts/infer_detector.py --ckpt "$w/model_last.pt" --frames-of train \
    --patients 100:400 --out "$RUN/out/preds/det_B100_seed0_train_100_400.jsonl"
  "$PY" -I scripts/make_pseudolabels.py --pred "$RUN/out/preds/det_B100_seed0_train_100_400.jsonl" \
    --n-expert 100 --tag det_B100_seed0 \
    --quality-out "$RUN/out/pseudolabel_quality_det_B100_seed0.json"
  sha256sum data/prep/lf/camus_C.json | sed "s|$REPO/||" > "$RUN/out/camus_C.sha256"
}
stage pseudolabels body
