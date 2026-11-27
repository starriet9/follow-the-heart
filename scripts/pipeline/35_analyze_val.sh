#!/usr/bin/env bash
# After session 1 (on pod 1, or locally on fetched results): the main-recipe rule (if
# results/main_recipe.json does not exist yet), the validation analysis with the fixed arm names of
# arms.tsv (missing arms skipped), then the validation gates.
# Usage: bash scripts/pipeline/35_analyze_val.sh [RESULTS_DIR] [OUT_DIR]
#   RESULTS_DIR default run_s1/pod1/out (fetched pod-1 outputs); OUT_DIR default results/val_session1.
#   Arms from other pods (seed 1, vt, B, C, specialists): FTH_EXTRA_RESULTS="run_s1/vt/out ..."
#   An arm enters only if its inference marker is done (markers.txt of the folder holding it;
#   select_arms.py); analyze.py then also refuses files that lack expected rows.
set -euo pipefail
# shellcheck source=scripts/pipeline/lib.sh
source "$(dirname "$0")/lib.sh"
R="${1:-run_s1/pod1/out}"; OUT="${2:-results/val_session1}"
if [ -n "${FTH_PY:-}" ]; then PY="$FTH_PY"
elif [ -x .venv/bin/python ]; then PY=.venv/bin/python
else PY=run/venv/bin/python; fi
[ -d "$R/preds" ] || { echo "no predictions in $R/preds"; exit 1; }
# shellcheck disable=SC2086
mapfile -t sel < <("$PY" -I scripts/pipeline/select_arms.py --split val --results "$R" ${FTH_EXTRA_RESULTS:-})
args=()
for x in "${sel[@]}"; do args+=(--arm "$x"); done
[ "${#args[@]}" -gt 0 ] || { echo "no arm found"; exit 1; }
MR="${FTH_MAIN_RECIPE:-results/main_recipe.json}"
ep3=$(printf '%s\n' "${sel[@]}" | sed -n 's/^vlm_a_ep3=//p')
ep6=$(printf '%s\n' "${sel[@]}" | sed -n 's/^vlm_a_ep6=//p')
if [ ! -f "$MR" ] && [ -n "$ep3" ] && [ -n "$ep6" ]; then
  "$PY" -I scripts/pipeline/choose_main_recipe.py --ep3 "$ep3" --ep6 "$ep6" \
    --index "${FTH_INDEX:-data/derived/index_trainval.json}" --out "$MR"
fi
"$PY" -I scripts/analyze.py --split val --index "${FTH_INDEX:-data/derived/index_trainval.json}" \
  --prior results/prior_train.json \
  --warp-truth "${FTH_WARP_TRUTH:-data/derived/warp_truth_val.json}" \
  --main-recipe "$MR" --out "$OUT" "${args[@]}" ${FTH_ROOT:+--root "$FTH_ROOT"} \
  ${FTH_ALLOW_MISSING_ROWS:+--allow-missing-rows}
"$PY" -I scripts/fill_wording.py --metrics "$OUT/metrics.json" --out "$OUT/wording.md" \
  --cv-metrics "${FTH_CV_METRICS:-results/cv/metrics_cv.json}"
set +e
"$PY" -I scripts/check_gates.py "$OUT/metrics.json" --w0 results/w0_gate.json --main-recipe "$MR"
rc=$?
set -e
echo "gates exit code $rc (1 = a gate failed or could not be evaluated)"
exit "$rc"
