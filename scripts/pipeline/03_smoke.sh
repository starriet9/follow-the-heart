#!/usr/bin/env bash
# Stage 03: 20-step LLaMA-Factory smoke runs of the main recipe and of the vision-tower arm.
# For each: s/step (main written to run/s_per_step.txt for the planner), peak GPU memory (sampled
# with nvidia-smi every 0.5 s), loss must decrease, and the saved adapter's tensor names must show
# no vision-tower LoRA (main) / vision-tower LoRA present (vt); peak GPU memory also from
# torch.cuda.max_memory_allocated of the training process (lf_train.py). Optional guard:
# FTH_MAX_S_PER_STEP / FTH_MAX_PEAK_GB (smoke_guard.py). Results: run/out/smoke.json,
# run/out/smoke_vt.json, run/out/adapter_targets_{smoke,smoke_vt}.json.
set -euo pipefail
# shellcheck source=scripts/pipeline/lib.sh
source "$(dirname "$0")/lib.sh"

one_smoke() {  # one_smoke NAME EXPECT_VISION(yes|no)
  local name="$1" vis="$2" mem="$RUN/logs/${1}_gpu_mem.log" pid
  "$PY" -I scripts/pipeline/check_lf_config.py "configs/lf/$name.yaml"
  rm -rf "${RUN:?}/vlm/$name"
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > "$mem" 2>/dev/null &
  pid=$!
  DISABLE_VERSION_CHECK=1 FTH_MEM_OUT="$RUN/out/${name}_torch_mem.json" \
    timeout "${FTH_SMOKE_TIMEOUT:-2400}" "$PY" -I scripts/pipeline/lf_train.py "configs/lf/$name.yaml" \
    model_name_or_path="$(model_path)" dataset_dir=data/prep/lf output_dir="$RUN/vlm/$name" || {
      kill "$pid" 2>/dev/null; exit 1; }
  kill "$pid" 2>/dev/null || true
  local extra=()
  [ "$name" = smoke ] && extra=(--s-per-step-out "$RUN/s_per_step.txt")
  "$PY" -I scripts/pipeline/smoke_report.py "$RUN/vlm/$name/trainer_log.jsonl" \
    --steps-full 1200 --gpu-mem-log "$mem" --torch-mem "$RUN/out/${name}_torch_mem.json" \
    --out "$RUN/out/$name.json" "${extra[@]}"
  "$PY" -I scripts/pipeline/check_adapter_targets.py "$RUN/vlm/$name" --expect-vision "$vis" \
    --out "$RUN/out/adapter_targets_$name.json"
}

body() {
  one_smoke smoke no
  # optional guard (FTH_MAX_S_PER_STEP, FTH_MAX_PEAK_GB, set by the launcher): stop before the
  # long run, with a one-line verdict in run/STATUS; the pod is left for the launcher to delete
  if ! "$PY" -I scripts/pipeline/smoke_guard.py "$RUN/out/smoke.json" \
       --max-s-per-step "${FTH_MAX_S_PER_STEP:-}" --max-peak-gb "${FTH_MAX_PEAK_GB:-}" \
       --status "$RUN/STATUS"; then
    cp "$RUN/STATUS" "$RUN/out/STATUS"; touch "$RUN/SMOKE_GUARD_STOP"; exit 3
  fi
  # The vision-tower run is a measurement only. If it fails (for example out of memory on a
  # 32 GB GPU), the failure is recorded and the session continues with the main recipe.
  local vt_rc
  set +e
  ( set -e; one_smoke smoke_vt yes )
  vt_rc=$?
  set -e
  if [ "$vt_rc" != 0 ]; then
    echo "{\"failed\": true, \"exit_code\": $vt_rc, \"note\": \"vision-tower smoke run failed; main recipe unaffected\"}" \
      > "$RUN/out/smoke_vt_failed.json"
    echo "  vision-tower smoke run failed (exit $vt_rc); recorded, continuing"
  fi
}
stage smoke body
