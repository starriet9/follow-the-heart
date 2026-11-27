#!/usr/bin/env bash
# Stage 11: U-Net arm, one seed: train (4,000 steps) and inference.
# Usage: 11_unet.sh SEED [--split val] [--fold K]
#   official: train on the 400 training patients, infer all queries of SPLIT
#     -> run/weights/unet_seed<S>, run/out/preds/unet_seed<S>_<split>.jsonl
#   --fold K: train on the training patients outside fold K, infer the clean ED/ES queries of the
#     fold's 80 held-out patients -> run/weights/folds/fold<K>/unet_seed<S>,
#     run/out/folds/fold<K>/preds/unet.jsonl
set -euo pipefail
# shellcheck source=scripts/pipeline/lib.sh
source "$(dirname "$0")/lib.sh"
seed="${1:?seed}"; shift
split="val"; fold=""
while [ $# -gt 0 ]; do
  case "$1" in
    --split) split="$2"; shift 2;;
    --fold) fold="$2"; shift 2;;
    *) echo "unknown argument $1"; exit 2;;
  esac
done
if [ -n "$fold" ]; then
  w="$RUN/weights/folds/fold$fold/unet_seed$seed"; name="fold${fold}_unet_seed$seed"
  out="$RUN/out/folds/fold$fold/preds/unet.jsonl"
  train_extra=(--fold "$fold")
  infer=(--split train --queries "data/prep/folds/queries_fold$fold.json" --seg data/prep/seg_train.npz)
else
  w="$RUN/weights/unet_seed$seed"; name="unet_seed${seed}_${split}"
  out="$RUN/out/preds/unet_seed${seed}_${split}.jsonl"
  train_extra=()
  infer=(--split "$split")
fi

body() {
  mkdir -p "$(dirname "$out")"
  [ -f "$w/model_last.pt" ] || "$PY" -I scripts/unet.py train --seed "$seed" --out "$w" "${train_extra[@]}"
  cp "$w/train_log.json" "$RUN/out/${name}_train_log.json"
  "$PY" -I scripts/unet.py infer --ckpt "$w/model_last.pt" "${infer[@]}" --out "$out"
}
stage "$name" body
