#!/usr/bin/env bash
# Stage 10: zero-shot base model on the clean validation queries (800).
set -euo pipefail
# shellcheck source=scripts/pipeline/lib.sh
source "$(dirname "$0")/lib.sh"
split="${1:-val}"

body() {
  "$PY" -I scripts/vlm_infer.py --model "$(model_path)" --split "$split" --conds clean \
    --batch 12 --max-new-tokens 128 --out "$RUN/out/preds/zeroshot_${split}.jsonl"
}
stage "zeroshot_${split}" body
