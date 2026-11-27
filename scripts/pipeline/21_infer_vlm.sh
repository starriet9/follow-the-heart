#!/usr/bin/env bash
# Stage 21: inference of one epoch's adapter of one LoRA run.
# Usage: 21_infer_vlm.sh RUN EPOCH [SPLIT]
#   official runs: all queries of SPLIT (default val) -> run/out/preds/<arm>_<split>.jsonl, where
#     <arm> carries the length (vlm_a_ep3, vlm_a_seed1_ep6, vlm_a_vt_ep3, vlm_b_ep6, ...);
#   fold runs (vlm_a_fold<K>): the clean ED/ES queries of the fold's 80 held-out training patients
#     (data/prep/folds/queries_fold<K>.json) -> run/out/folds/fold<K>/preds/vlm_ep<E>.jsonl.
set -euo pipefail
# shellcheck source=scripts/pipeline/lib.sh
source "$(dirname "$0")/lib.sh"
run="${1:?run}"; ep="${2:?epoch 1-6}"; split="${3:-val}"
ad="$RUN/vlm/$("$PY" -I scripts/pipeline/lf_runs.py checkpoint "$run" "$ep")"
arm=$("$PY" -I scripts/pipeline/lf_runs.py arm "$run" "$ep")
fold=$("$PY" -I scripts/pipeline/lf_runs.py fold "$run")
if [ "$fold" -ge 0 ]; then
  q=(--queries "data/prep/folds/queries_fold$fold.json")
  out="$RUN/out/folds/fold$fold/preds/$arm.jsonl"; tag="infer_fold${fold}_$arm"
else
  q=(--split "$split")
  out="$RUN/out/preds/${arm}_${split}.jsonl"; tag="infer_${arm}_${split}"
fi

body() {
  [ -f "$ad/adapter_model.safetensors" ] || { echo "missing adapter $ad"; exit 1; }
  mkdir -p "$(dirname "$out")"
  "$PY" -I scripts/vlm_infer.py --model "$(model_path)" --adapter "$ad" "${q[@]}" \
    --batch 12 --max-new-tokens 64 --out "$out"
}
stage "$tag" body
