#!/usr/bin/env bash
# Local, after session 2: analysis of the fetched test predictions with the fixed arm names of
# arms.tsv (an arm enters only if its test_* marker is done and its file is listed, with a
# matching checksum, in preds_test.sha256), the LA-mask count check, and the GIF case rule.
# Starts with scripts/pipeline/freeze_check.sh (override: FTH_ALLOW_FREEZE_DIFF=1, printed).
# Usage: FTH_UNSEAL_TEST=1 bash scripts/pipeline/50_analyze_test.sh [--inference-ended]
#            [RESULTS_DIR] [OUT_DIR]
#   End of inference (PRESPEC section 3): the first run needs --inference-ended, the operator's
#   confirmation that inference has ended. It refuses if a required arm is missing, writes
#   run_s2/INFERENCE_ENDED (time and the arms run / not run), prints the line to append to
#   PRESPEC section 8 and exits without analyzing; the analysis is the next run, without the
#   flag. After that no further arm may be inferred (launch_session2.sh --resume then accepts
#   only clip jobs), and every run refuses if the selected arms differ from the recorded list
#   (an arm not recorded: override --allow-arms-after-end, written into summary.md). It
#   refuses while a session-2 pod state is active (pod not finished) in FTH_OPS_STATE_DIR;
#   without it the check is skipped.
#   RESULTS_DIR default run_s2/test/out (fetched run/out of session 2); OUT_DIR default results/test.
#   Every other run_s2/test*/out folder (a resumed pod) is read too (FTH_S2_RESULTS: explicit
#   space-separated list). A required arm that is not selected stops the analysis unless
#   FTH_ALLOW_MISSING_REQUIRED=1 (written into summary.md).
# Needs the test patients under data/camus (masks, pixel spacing, half-sequences are read by the
# analysis) and the same freeze guards as the GPU stages.
set -euo pipefail
# shellcheck source=scripts/pipeline/lib.sh
source "$(dirname "$0")/lib.sh"
require_unsealed
# the working tree must equal the freeze commit for code and frozen inputs (override printed)
if [ "${FTH_ALLOW_FREEZE_DIFF:-0}" = 1 ]; then
  echo "WARNING: FTH_ALLOW_FREEZE_DIFF=1: the freeze check is overridden"
  bash scripts/pipeline/freeze_check.sh --allow-diff || true
else
  bash scripts/pipeline/freeze_check.sh
fi
ENDED_FLAG=0; AFTER_END_OK=0; pos=()
for x in "$@"; do
  case "$x" in
    --inference-ended) ENDED_FLAG=1;;
    --allow-arms-after-end) AFTER_END_OK=1;;
    *) pos+=("$x");;
  esac
done
S2ROOT="${FTH_RUN_S2_ROOT:-run_s2}"
R="${pos[0]:-$S2ROOT/test/out}"; OUT="${pos[1]:-results/test}"
# no analysis while a session-2 pod of this test run is still active (not finished)
if [ -n "${FTH_OPS_STATE_DIR:-}" ]; then
  SD="$FTH_OPS_STATE_DIR"
  for st in "$SD/session.env" "$SD"/pods/*/session.env; do
    [ -f "$st" ] || continue
    if grep -qx 'SESSION=2' "$st" && grep -q '^POD_ID=' "$st" && ! grep -qx 'REHEARSAL=1' "$st"; then
      echo "refusing: a session-2 pod is still active ($st); fetch and finish it first"; exit 1
    fi
  done
else
  echo "pod-state check skipped (FTH_OPS_STATE_DIR not set)"
fi
if [ -n "${FTH_PY:-}" ]; then PY="$FTH_PY"
elif [ -x .venv/bin/python ]; then PY=.venv/bin/python
else PY=run/venv/bin/python; fi
[ -d "$R/preds" ] || { echo "no predictions in $R/preds"; exit 1; }
merged="$RUN/merged_test"; mkdir -p "$merged"
# results folders: R (index, warp truth) plus every other session-2 folder (a resumed pod writes
# run_s2/test_r2, test_r3, ...); FTH_S2_RESULTS overrides the list
if [ -n "${FTH_S2_RESULTS:-}" ]; then
  read -r -a dirs <<< "$FTH_S2_RESULTS"
else
  dirs=("$R")
  for d in "$S2ROOT"/test*/out; do
    [ -d "$d" ] && [ "$(cd "$d" && pwd)" != "$(cd "$R" && pwd)" ] && dirs+=("$d")
  done
fi
echo "results folders: ${dirs[*]}"
mapfile -t sel < <("$PY" -I scripts/pipeline/select_arms.py --split test --results "${dirs[@]}")
args=(); have=()
for x in "${sel[@]}"; do
  arm="${x%%=*}"; f="${x#*=}"; have+=("$arm")
  if [ "$arm" = zeroshot ]; then
    # clean + the warp files allowed by the zero-shot rule (stage done, files checksummed), from
    # the folder that holds the zero-shot run; the merged copy is a new writable file
    zd="$(dirname "$(dirname "$f")")"
    rm -f "$merged/zeroshot_test.jsonl"
    cat "$f" > "$merged/zeroshot_test.jsonl"
    if grep -qx 'test_zeroshot_warp.done' "$zd/markers.txt" 2> /dev/null; then
      for w in "$zd"/preds/zeroshot_warp_*_test.jsonl; do
        [ -f "$w" ] || continue
        grep -q " preds/$(basename "$w")\$" "$zd/preds_test.sha256" \
          || { echo "refusing: $(basename "$w") not in preds_test.sha256"; exit 1; }
        cat "$w" >> "$merged/zeroshot_test.jsonl"
      done
    fi
    f="$merged/zeroshot_test.jsonl"
  fi
  args+=(--arm "$arm=$f")
done
[ "${#args[@]}" -gt 0 ] || { echo "no arm found"; exit 1; }
# the arms PRESPEC section 1 never drops (VLM-A at both lengths, detector and U-Net seed 0; the
# prior needs no file; zero-shot runs fifth but is not on that list)
missing_req=()
for r in vlm_a_ep3 vlm_a_ep6 detector unet; do
  printf '%s\n' "${have[@]}" | grep -qx "$r" || missing_req+=("$r")
done
if [ "${#missing_req[@]}" -gt 0 ]; then
  if [ "${FTH_ALLOW_MISSING_REQUIRED:-0}" = 1 ]; then
    echo "WARNING: required arms missing (override FTH_ALLOW_MISSING_REQUIRED=1): ${missing_req[*]}"
  else
    echo "refusing: required arms not available (done marker + listed checksum): ${missing_req[*]}"
    echo "(override with FTH_ALLOW_MISSING_REQUIRED=1; the override is printed in summary.md)"
    exit 1
  fi
fi
# arms of arms.tsv with test inference that were not run (reported as not run)
not_run=()
while IFS= read -r a; do
  printf '%s\n' "${have[@]}" | grep -qx "$a" || not_run+=("$a")
done < <(arms_rows | awk -F'\t' '$6 == "yes" || $6 == "optional" { print $1 }')
echo "arms run: ${have[*]}"
echo "arms not run: ${not_run[*]:-none}"
# the end of inference: confirmed once by the operator, before the first test metric
ENDED="$S2ROOT/INFERENCE_ENDED"
if [ ! -f "$ENDED" ]; then
  if [ "$ENDED_FLAG" != 1 ]; then
    echo "refusing: first analysis of the test predictions. Confirm that inference has ended"
    echo "(no further arm will be inferred) by re-running with --inference-ended."
    exit 1
  fi
  if [ "${#missing_req[@]}" -gt 0 ]; then
    echo "refusing: inference cannot end before the required arms are complete: ${missing_req[*]}"
    exit 1
  fi
  stamp=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  mkdir -p "$S2ROOT"
  { echo "ended_utc=$stamp"; echo "arms_run=${have[*]}"; echo "arms_not_run=${not_run[*]:-none}"; } \
    > "$ENDED"
  echo "wrote $ENDED. Append this line to PRESPEC.md section 8:"
  echo "  $stamp: test inference ended; arms run: ${have[*]}; arms not run: ${not_run[*]:-none}."
  echo "recorded; append the line to PRESPEC.md section 8, then run again without the flag"
  exit 0   # no test metric in this invocation: the analysis is always a second run
fi
if [ "$ENDED_FLAG" = 1 ]; then
  echo "inference was already marked as ended ($(head -n 1 "$ENDED")); run without the flag"
  exit 0
fi
# the arms analyzed must be exactly the arms recorded at the end of inference
rec=$(sed -n 's/^arms_run=//p' "$ENDED")
after=(); gone=()
for a in "${have[@]}"; do grep -qw -- "$a" <<< "$rec" || after+=("$a"); done
for a in $rec; do printf '%s\n' "${have[@]}" | grep -qx -- "$a" || gone+=("$a"); done
if [ "${#gone[@]}" -gt 0 ] || [ "${#after[@]}" -gt 0 ]; then
  echo "arms recorded at the end of inference: $rec"
  echo "arms selected now:                     ${have[*]}"
fi
if [ "${#gone[@]}" -gt 0 ]; then
  echo "refusing: arms recorded at the end of inference are missing now: ${gone[*]}"; exit 1
fi
if [ "${#after[@]}" -gt 0 ]; then
  if [ "$AFTER_END_OK" = 1 ]; then
    echo "WARNING: arms not in the end-of-inference record (override --allow-arms-after-end): ${after[*]}"
  else
    echo "refusing: arms not in the end-of-inference record: ${after[*]}"
    echo "(override with --allow-arms-after-end; the override is printed in summary.md)"
    exit 1
  fi
fi
"$PY" -I scripts/analyze.py --split test --index "$R/derived/index_test.json" \
  --prior results/prior_train.json --warp-truth "$R/derived/warp_truth_test.json" \
  --main-recipe results/main_recipe.json --out "$OUT" "${args[@]}" ${FTH_ROOT:+--root "$FTH_ROOT"} \
  ${FTH_ALLOW_MISSING_ROWS:+--allow-missing-rows}
if [ "${#after[@]}" -gt 0 ]; then
  { echo; echo "**WARNING: arms inferred after the end of inference, analyzed with --allow-arms-after-end:** ${after[*]}"; } \
    >> "$OUT/summary.md"
fi
if [ "${#missing_req[@]}" -gt 0 ]; then
  { echo; echo "**WARNING: analyzed without required arms (FTH_ALLOW_MISSING_REQUIRED=1):** ${missing_req[*]}"; } \
    >> "$OUT/summary.md"
fi
"$PY" -I scripts/pipeline/la_count.py --index "$R/derived/index_test.json" \
  --out "$OUT/la_count.json"
# the PRESPEC section-5 wording filled by its rules (cross-validation metrics if present)
"$PY" -I scripts/fill_wording.py --metrics "$OUT/metrics.json" --out "$OUT/wording.md" \
  --cv-metrics "${FTH_CV_METRICS:-results/cv/metrics_cv.json}"
"$PY" -I - "$OUT/metrics.json" "${dirs[@]}" <<'PY'
import json, os, sys
m = json.load(open(sys.argv[1]))
g = m.get("gif_case")
print("GIF case rule:", json.dumps(g))
if g and g.get("pid"):   # in every results folder of the run (first and resumed pods)
    n, where = 0, []
    for d in sys.argv[2:]:
        clip = os.path.join(d, "preds", "clips_vlm_a_test.jsonl")
        k = sum(1 for l in open(clip) if f'"{g["pid"]}_4CH_f' in l) if os.path.isfile(clip) else 0
        if k:
            n += k
            where.append(clip)
    print(f"clip predictions of the case (vlm_a): {n} rows"
          + (f" in {', '.join(where)}" if n else "  [MISSING]"))
PY
