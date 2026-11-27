#!/usr/bin/env bash
# Stage 12: detector arm, one seed: train (4,000 iterations) and inference.
# Usage: 12_detector.sh SEED [--patients-first 100] [--split val] [--fold K]
#   official: tag det_A_seed<S> (all 400 patients) or det_B100_seed<S> (first 100 lines; the
#     labeling detector of VLM-C) -> run/out/preds/<tag>_<split>.jsonl
#   --fold K: train on the training patients outside fold K, infer the fold's held-out clean
#     ED/ES queries -> run/weights/folds/fold<K>/det_seed<S>, run/out/folds/fold<K>/preds/detector.jsonl
set -euo pipefail
# shellcheck source=scripts/pipeline/lib.sh
source "$(dirname "$0")/lib.sh"
seed="${1:?seed}"; shift
first=0; split="val"; fold=""
while [ $# -gt 0 ]; do
  case "$1" in
    --patients-first) first="$2"; shift 2;;
    --split) split="$2"; shift 2;;
    --fold) fold="$2"; shift 2;;
    *) echo "unknown argument $1"; exit 2;;
  esac
done
if [ -n "$fold" ]; then
  tag="fold${fold}_det_seed$seed"; w="$RUN/weights/folds/fold$fold/det_seed$seed"
  out="$RUN/out/folds/fold$fold/preds/detector.jsonl"
  train_extra=(--fold "$fold"); infer=(--queries "data/prep/folds/queries_fold$fold.json")
  name="$tag"
else
  if [ "$first" -gt 0 ]; then tag="det_B${first}_seed$seed"; else tag="det_A_seed$seed"; fi
  w="$RUN/weights/$tag"; out="$RUN/out/preds/${tag}_${split}.jsonl"
  train_extra=(--patients-first "$first"); infer=(--split "$split")
  name="${tag}_${split}"
fi

body() {
  mkdir -p "$(dirname "$out")"
  [ -f "$w/model_last.pt" ] || "$PY" -I scripts/train_detector.py --seed "$seed" --out "$w" \
    "${train_extra[@]}"
  cp "$w/train_log.json" "$RUN/out/${tag}_train_log.json"
  "$PY" -I scripts/infer_detector.py --ckpt "$w/model_last.pt" "${infer[@]}" --out "$out"
}
stage "$name" body
