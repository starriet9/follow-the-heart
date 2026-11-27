#!/usr/bin/env bash
# Stage 42 (session 2): test inference, each job exactly once.
# Usage: 42_test_infer.sh verify | ARM | clips:ARM | zeroshot_warp | preflight:ARM
#   verify         check every weight file against weights.sha256 (recorded at the freeze)
#   preflight:ARM  the pre-flight check (PRESPEC section 3; 39_preflight.sh): the same inference
#                  code path on the clean LV/LA validation queries of the first 25 validation
#                  patients (prepared under data/preflight/prep), before any test file exists;
#                  ARM is one of vlm_a_ep3, vlm_a_ep6, detector, unet
#   ARM            all test queries of one arm of arms.tsv (zero-shot: clean queries only)
#   clips:ARM      display-only clip queries (zeroshot, detector, unet; 'vlm_a' = VLM-A seed 0 and
#                  'vlm_a_vt' = the vision-tower run, each at the main training length of
#                  results/main_recipe.json); never read by the analysis
#   zeroshot_warp  warp queries for the zero-shot model, only for a chamber whose clean test mean
#                  IoU exceeds the prior's (PRESPEC section 1)
# A weight set is re-verified right before use; any mismatch refuses the job. A finished
# prediction file (stage marker) is never re-run (the stage is skipped). An interrupted run
# (file present, marker absent; PRESPEC section 3): a detector or U-Net file is moved to
# run/out/discarded_incomplete/ (fetched, never analyzed; a log line names it) and the arm is
# rerun; a VLM file is completed for the unanswered queries only (vlm_infer.py resumes by qid and
# refuses rows of another adapter, recorded in <file>.source.json). Finished files are made
# read-only.
# FTH_VLM_INFER can point to another implementation (used only by the CPU rehearsal).
set -euo pipefail
# shellcheck source=scripts/pipeline/lib.sh
source "$(dirname "$0")/lib.sh"
job="${1:?job}"
case "$job" in
  verify|preflight:*) require_preflight_allowed;;   # also in a rehearsal (no test file)
  *) refuse_in_rehearsal; require_unsealed;;
esac
W="$RUN/weights"
VLM_INFER="${FTH_VLM_INFER:-scripts/vlm_infer.py}"
SPLIT="test"; PREP="data/prep"; LIST="$RUN/out/preds_test.sha256"

verify_set() {  # verify_set RELPATH: every manifest line under RELPATH must match; >= 1 line
  local rel="$1" n
  n=$(awk -v p="$rel" '{ f = $2; sub(/^\*/, "", f) } f == p || index(f, p "/") == 1' weights.sha256 | wc -l)
  [ "$n" -ge 1 ] || { echo "refusing: $rel is not in weights.sha256"; return 1; }
  awk -v p="$rel" '{ f = $2; sub(/^\*/, "", f) } f == p || index(f, p "/") == 1' weights.sha256 \
    | (cd "$W" && sha256sum --strict -c -) || { echo "refusing: sha256 mismatch in $rel"; return 1; }
}

finish_file() { chmod a-w "$1"; sha256sum "$1" | sed "s|  $RUN/out/|  |" >> "$LIST"; }

run_arm() {  # run_arm ARM QUERIES OUT [extra vlm args]
  local arm="$1" queries="$2" out="$3"; shift 3
  local kind w
  kind=$(arm_field "$arm" 2); w=$(arm_field "$arm" 3)
  [ -n "$kind" ] || { echo "unknown arm $arm"; return 1; }
  # here the stage marker is absent (a done stage is skipped), so an existing file is incomplete
  if [ -f "$out" ] && [ "$kind" != vlm ] && [ "$kind" != zeroshot ]; then
    local dd; dd="$RUN/out/discarded_incomplete/$(date -u +%Y%m%dT%H%M%SZ)"
    mkdir -p "$dd"; mv "$out" "$dd/"
    # the U-Net's run summary (<stem>_summary.json) goes with its prediction file
    if [ -f "${out%.jsonl}_summary.json" ]; then mv "${out%.jsonl}_summary.json" "$dd/"; fi
    echo "incomplete $(basename "$out") (no done marker) moved to $dd; rerunning $arm" \
      | tee -a "$RUN/logs/pipeline.log"
  elif [ -f "$out" ] && [ ! -w "$out" ]; then
    chmod u+w "$out"   # an unmarked VLM file: completed for its unanswered queries only
  fi
  case "$kind" in
    zeroshot)
      "$PY" -I "$VLM_INFER" --model "$(model_path)" --prep "$PREP" --queries "$queries" \
        --batch 12 --max-new-tokens 128 --out "$out" "$@";;
    vlm)
      verify_set "$w"
      "$PY" -I "$VLM_INFER" --model "$(model_path)" --adapter "$W/$w" --prep "$PREP" \
        --queries "$queries" --batch 12 --max-new-tokens 64 --out "$out" "$@";;
    det)
      verify_set "$w"
      "$PY" -I scripts/infer_detector.py --ckpt "$W/$w" --prep "$PREP" --queries "$queries" \
        --out "$out";;
    unet)
      verify_set "$w"
      local seg="$PREP/seg_$SPLIT.npz"
      case "$queries" in *clips*) seg="$PREP/seg_clips_$SPLIT.npz";; esac
      "$PY" -I scripts/unet.py infer --ckpt "$W/$w" --prep "$PREP" --split "$SPLIT" \
        --queries "$queries" --seg "$seg" --out "$out";;
  esac
  finish_file "$out"
}

case "$job" in
  verify)
    body() {
      [ -s weights.sha256 ] || { echo "refusing: weights.sha256 missing"; exit 1; }
      (cd "$W" && sha256sum --strict -c -) < weights.sha256
      cp weights.sha256 "$RUN/out/weights.sha256"
    }
    stage weights_verified body;;
  zeroshot_warp)
    body() {
      is_done test_zeroshot || { echo "zero-shot clean predictions missing"; exit 1; }
      local el c
      el=$("$PY" -I scripts/pipeline/zs_vs_prior.py --pred "$RUN/out/preds/zeroshot_test.jsonl" \
            --index data/derived/index_test.json --split test \
            --out "$RUN/out/zeroshot_warp_decision_test.json" | tail -n 1)
      for c in ${el//,/ }; do
        local tmpq="$RUN/queries_zs_warp_${c}_test.json"
        "$PY" -I -c "
import json, sys
q = [x for x in json.load(open('data/prep/queries_test.json'))
     if x['cond'] in ('warp_${c}_110', 'warp_${c}_090')]
json.dump(q, open(sys.argv[1], 'w'))" "$tmpq"
        run_arm zeroshot "$tmpq" "$RUN/out/preds/zeroshot_warp_${c}_test.jsonl"
      done
      echo "zero-shot warp chambers: ${el:-none}"
    }
    stage test_zeroshot_warp body;;
  preflight:*)
    arm="${job#preflight:}"
    case "$arm" in vlm_a_ep3|vlm_a_ep6|detector|unet) ;; *) echo "no pre-flight for $arm"; exit 1;; esac
    SPLIT="val"; PREP="data/preflight/prep"; LIST="$RUN/out/preflight/preds_preflight.sha256"
    body() {
      local out="$RUN/out/preflight/${arm}_val.jsonl"
      [ -s "$RUN/preflight_queries_val.json" ] || { echo "pre-flight queries missing"; exit 1; }
      mkdir -p "$RUN/out/preflight"
      rm -f "$out" "$out.timing.json" "$out.source.json"   # a validation re-run (no test file)
      run_arm "$arm" "$RUN/preflight_queries_val.json" "$out"
    }
    stage "preflight_$arm" body;;
  clips:*)
    arm="${job#clips:}"
    case "$arm" in vlm_a|vlm_a_vt) arm="${arm}_ep$(main_epochs)";; esac
    case "$(arm_field "$arm" 5)" in yes|main) ;; *) echo "no clip inference for $arm"; exit 1;; esac
    body() {
      local extra=()
      [ "$arm" = zeroshot ] && extra=(--conds clip)
      run_arm "$arm" data/prep/queries_clips_test.json "$RUN/out/preds/clips_${job#clips:}_test.jsonl" \
        "${extra[@]}"
    }
    stage "test_clips_${job#clips:}" body;;
  *)
    arm="$job"
    case "$(arm_field "$arm" 6)" in yes|optional) ;; *) echo "$arm is not inferred on the test split"; exit 1;; esac
    body() {
      if [ "$arm" = zeroshot ]; then
        run_arm zeroshot data/prep/queries_test.json "$RUN/out/preds/zeroshot_test.jsonl" \
          --conds clean
      else
        run_arm "$arm" data/prep/queries_test.json "$RUN/out/preds/${arm}_test.jsonl"
      fi
    }
    stage "test_$arm" body;;
esac
