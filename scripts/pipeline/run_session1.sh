#!/usr/bin/env bash
# Session-1 orchestrator (training and validation on the official split, and the cross-validation
# folds). One machine runs one or more ITEMS; each stage is skipped if done, and a stage whose
# projected duration would pass the deadline is not started. Results are collected after every
# stage (30_collect.sh), so an early stop loses nothing already computed.
#
# Usage (from the repository root):
#   bash scripts/pipeline/run_session1.sh [--deadline EPOCH] [--items ITEM,ITEM,...]
#   DRY_RUN=1 bash scripts/pipeline/run_session1.sh [...]     # print the plan, run nothing
# ITEMS (default pod1):
#   pod1     smoke (main + vision-tower measurements), coordinate check, VLM-A seed 0 stage 1
#            with detector seeds 0-2, U-Net seeds 0-2 in the background, validation inference
#            of epochs 1-3, zero-shot, stage 2, epochs 4-6, main-recipe rule, validation
#            analysis and gates
#   fold:K   cross-validation fold K (0-4): VLM (3 + 3 epochs) on the 320 training-fold
#            patients with the fold's detector and U-Net in the background; held-out inference
#            of the VLM at epochs 3 and 6, the detector and the U-Net
#   vt       vision-tower arm (3 + 3), validation inference at epochs 3 and 6
#   vt_seed1 the vision-tower recipe with seed 1 (optional; same as vt)
#   seed1    VLM-A seed 1 (3 + 3), validation inference at epochs 3 and 6
#   b        VLM-B (3 + 3 epochs' worth of steps), validation inference at epochs 3 and 6
#   c        labeling detector (100 patients) -> pseudo-labels -> VLM-C (3 + 3), inference
#   mergecheck   merged vs unmerged LoRA (VLM-A seed 0, main recipe) on 200 fixed validation
#            queries -> run/out/mergecheck.json (optional; needs pod 1's main_recipe.json)
#   specialists  detector and U-Net seeds $SPECIALIST_SEEDS (default "1 2"), foreground; with
#            POD1_SPECIALIST_SEEDS="0" pod 1 trains only the seed-0 specialists
# Prerequisites (setup, model, data, prep) always run. Projected durations use the s/step of the
# smoke run (run/s_per_step.txt), else $S_PER_STEP, else 6.99 s/step (pilot, A40).
# GPU memory: below 40 GB total (e.g. a 32 GB card) nothing shares the GPU with VLM training:
# coordinate check and zero-shot, then the detectors and U-Nets (each one only if the VLM run still
# fits after it; otherwise deferred to item 'specialists'), then each VLM stage alone. At
# 40 GB or more the specialists run in the background during VLM stage 1. The total memory is
# read with nvidia-smi (dry run: $GPU_MEM_GB, default 48).
# Optional smoke guard (03_smoke.sh): FTH_MAX_S_PER_STEP, FTH_MAX_PEAK_GB.
set -euo pipefail

P="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$P/../.." && pwd)"
cd "$REPO"
# run/ must exist before the first status line (the stage scripts create it only later)
[ "${DRY_RUN:-0}" = 1 ] || mkdir -p run/markers run/logs run/out
if [ -s run/s_per_step.txt ]; then SPS=$(cat run/s_per_step.txt); else SPS="${S_PER_STEP:-6.99}"; fi
SLOWDOWN="${SLOWDOWN:-1.10}"   # VLM step-time factor while specialists share the GPU [estimate]
fsec() { awk "BEGIN { printf \"%d\", ($1) + 0.5 }"; }
EST_setup=${EST_setup:-900}; EST_model=${EST_model:-900}; EST_data=${EST_data:-1200}
EST_prep=${EST_prep:-300}; EST_folds=${EST_folds:-120}
EST_smoke=${EST_smoke:-$(fsec "2 * (20 * $SPS * 1.3 + 600)")}   # main + vision tower
EST_coords=${EST_coords:-600}
EST_stage=${EST_stage:-$(fsec "1200 * $SPS + 600")}              # one stage of 1,200 steps
EST_stage_bg=${EST_stage_bg:-$(fsec "1200 * $SPS * $SLOWDOWN + 600")}  # ... sharing the GPU
EST_fstage=${EST_fstage:-$(fsec "960 * $SPS + 600")}              # fold stage, 960 steps
EST_fstage_bg=${EST_fstage_bg:-$(fsec "960 * $SPS * $SLOWDOWN + 600")}
EST_vtstage=${EST_vtstage:-$(fsec "1200 * $SPS * ${VT_FACTOR:-1.3} + 600")}  # [estimate]
EST_infer=${EST_infer:-$(fsec "1600 * 0.26 + 120")}       # pilot: 0.25 s/query, batch 12
EST_finfer=${EST_finfer:-$(fsec "1280 * 0.26 + 120")}     # fold: 80 patients x 16 queries
EST_zeroshot=${EST_zeroshot:-$(fsec "800 * 0.57 + 60")}
EST_unet=${EST_unet:-1200}; EST_det=${EST_det:-2400}; EST_pseudo=${EST_pseudo:-300}
EST_choose=${EST_choose:-60}; EST_analyze=${EST_analyze:-300}
RESERVE=${RESERVE:-600}

DEADLINE=""; ITEMS="pod1"
while [ $# -gt 0 ]; do
  case "$1" in
    --deadline) DEADLINE="$2"; shift 2;;
    --items|--only) ITEMS="$2"; shift 2;;
    *) echo "unknown argument $1" >&2; exit 2;;
  esac
done
T0=$(date +%s)
DEADLINE="${DEADLINE:-$((T0 + 16200))}"
DRY="${DRY_RUN:-0}"
if [ "$DRY" = 1 ]; then
  GPU_GB="${GPU_MEM_GB:-48}"
else
  GPU_GB=$( { nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null \
             || true; } | head -n 1 | awk '{ printf "%d", $1 / 1024 }' || true)
  GPU_GB="${GPU_GB:-0}"
fi
if [ "$GPU_GB" -ge 40 ]; then SCHEDULE=concurrent; else SCHEDULE=sequential; fi
SIM=$T0; BG_SIM=0; STOPPED=0; BG_PID=""
now() { if [ "$DRY" = 1 ]; then echo "$SIM"; else date +%s; fi; }
hm() { local s=$(( $1 < 0 ? 0 : $1 )); printf '%d:%02d' $((s / 3600)) $(((s % 3600) / 60)); }
fits() { [ $(( $(now) + $1 + RESERVE )) -le "$DEADLINE" ]; }
say() { echo "[session1 $(date -u +%H:%M:%S)] $*"; }
collect() { [ "$DRY" = 1 ] || bash "$P/30_collect.sh" || say "collect failed (continuing)"; }
# one-line status in run/STATUS (polled by the operator's watchdog); a smoke-guard verdict is
# never overwritten
status() {
  [ "$DRY" = 1 ] && return 0
  [ -f run/SMOKE_GUARD_STOP ] && return 0
  echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" > run/STATUS
}
mark_done() { [ -f "run/markers/$1.done" ]; }

fg() {   # fg NAME EST CMD...: run in the foreground if it fits before the deadline
  local name="$1" est="$2"; shift 2
  if [ "$STOPPED" = 1 ]; then echo "  skip  $name (stopped)"; return 1; fi
  if ! fits "$est"; then
    echo "  STOP  before $name: needs $(hm "$est"), deadline in $(hm $((DEADLINE - $(now) - RESERVE))) (after reserve)"
    STOPPED=1; return 1
  fi
  if [ "$DRY" = 1 ]; then
    printf '  T+%-6s %-34s %6s  -> T+%s\n' "$(hm $((SIM - T0)))" "$name" "$(hm "$est")" "$(hm $((SIM + est - T0)))"
    SIM=$((SIM + est)); return 0
  fi
  say "stage $name (projected $(hm "$est"))"
  status "RUNNING $name (projected $(hm "$est"); ${SCHEDULE} schedule)"
  if "$@"; then collect; return 0; fi
  collect; say "stage $name failed"; status "FAILED $name (continuing where possible)"; return 1
}

bg_chain() {   # bg_chain "EST NAME CMD ARGS..." ...: background jobs one after the other
  if [ "$DRY" = 1 ]; then
    BG_SIM=$SIM
    local j est name
    for j in "$@"; do
      read -r est name _ <<< "$j"
      if [ $((BG_SIM + est + RESERVE)) -le "$DEADLINE" ]; then
        printf '  T+%-6s %-34s %6s  -> T+%s   [background]\n' "$(hm $((BG_SIM - T0)))" "$name" "$(hm "$est")" "$(hm $((BG_SIM + est - T0)))"
        BG_SIM=$((BG_SIM + est))
      else
        echo "  skip  $name [background]: would pass the deadline"
      fi
    done
    return
  fi
  (
    for j in "$@"; do
      read -r est name cmd <<< "$j"
      [ $(( $(date +%s) + est + RESERVE )) -le "$DEADLINE" ] || { say "bg: no time for $name"; break; }
      # shellcheck disable=SC2086
      bash $cmd || say "bg: $name failed"
      collect
    done
  ) >> run/logs/background_chain.log 2>&1 &
  BG_PID=$!
  say "background chain started (pid $BG_PID)"
}

fg_chain() {   # fg_chain "EST NAME CMD ARGS..." ...: the same jobs, in the foreground
  local j est name cmd deferring=0
  for j in "$@"; do
    read -r est name cmd <<< "$j"
    # a job is deferred (not a stop) if it would leave less than $KEEP_FOR seconds for what
    # must follow it (pod 1, sequential schedule: the VLM run); once one job is deferred, all
    # later (lower-priority) jobs are deferred too
    if [ "${KEEP_FOR:-0}" -gt 0 ] && { [ "$deferring" = 1 ] || ! fits $((est + KEEP_FOR)); }; then
      deferring=1
      echo "  defer $name: it would leave too little time for the VLM run (run it later with item 'specialists')"
      [ "$DRY" = 1 ] || status "DEFERRED $name (time kept for the VLM run)"
      continue
    fi
    # shellcheck disable=SC2086
    fg "$name" "$est" bash $cmd || true
  done
}

wait_bg() {
  if [ "$DRY" = 1 ]; then [ "$SIM" -ge "$BG_SIM" ] || SIM=$BG_SIM; return 0; fi
  [ -n "$BG_PID" ] || return 0
  say "waiting for the background chain"
  while kill -0 "$BG_PID" 2>/dev/null && fits 0; do sleep 30; done
  BG_PID=""
}

two_stage() {  # two_stage RUN EST_STAGE1 EST_STAGE2 INFER_EST EPOCHS_STAGE1 EPOCHS_STAGE2 [SPLIT]
  local run="$1" est1="$2" est="$3" iest="$4" e1="$5" e2="$6" split="${7:-val}" e
  local n1 n2; n1=$(wc -w <<< "$e1"); n2=$(wc -w <<< "$e2")
  if ! fits $((est1 + est + (n1 + n2) * iest)); then
    echo "  STOP  before $run: both stages + inference need $(hm $((est1 + est + (n1 + n2) * iest))), deadline in $(hm $((DEADLINE - $(now) - RESERVE)))"
    STOPPED=1; return 1
  fi
  fg "vlm_$run" "$est1" bash "$P/20_train_vlm.sh" "$run" || return 1
  for e in $e1; do fg "infer_${run}_ep$e" "$iest" bash "$P/21_infer_vlm.sh" "$run" "$e" "$split" || true; done
  [ "${AFTER_STAGE1:-}" ] && $AFTER_STAGE1
  fg "vlm_${run}_s2" "$est" bash "$P/20_train_vlm.sh" "${run}_s2" || return 1
  for e in $e2; do fg "infer_${run}_ep$e" "$iest" bash "$P/21_infer_vlm.sh" "$run" "$e" "$split" || true; done
}

# ---------------------------------------------------------------- prerequisites
echo "session 1: GPU ${GPU_GB} GB -> ${SCHEDULE} schedule; pod-1 specialist seeds: ${POD1_SPECIALIST_SEEDS:-0 1 2}"
status "STARTED items ${ITEMS}; GPU ${GPU_GB} GB, ${SCHEDULE} schedule"
echo "session 1: items ${ITEMS}; deadline T+$(hm $((DEADLINE - T0))); s/step $SPS; stage $(hm "$EST_stage") ($(hm "$EST_stage_bg") sharing the GPU; fold $(hm "$EST_fstage"), vt $(hm "$EST_vtstage")); inference $(hm "$EST_infer"); dry_run=$DRY"
fg setup "$EST_setup" bash "$P/00_setup.sh" || exit 1
MODEL_PID=""
if [ "$DRY" = 1 ]; then
  printf '  T+%-6s %-34s %6s  -> T+%s   [background]\n' "$(hm $((SIM - T0)))" model "$(hm "$EST_model")" "$(hm $((SIM + EST_model - T0)))"
  MODEL_END=$((SIM + EST_model))
else
  bash "$P/04_model.sh" > /dev/null 2>&1 &
  MODEL_PID=$!
fi
fg data "$EST_data" bash "$P/01_data.sh" || exit 1
fg prep "$EST_prep" bash "$P/02_prep.sh" || exit 1
wait_model() {
  if [ "$DRY" = 1 ]; then [ "$SIM" -ge "$MODEL_END" ] || SIM=$MODEL_END; return 0; fi
  [ -z "$MODEL_PID" ] || { wait "$MODEL_PID" || true; MODEL_PID=""; }
  mark_done model || { say "model download failed"; collect; exit 1; }
}

# ---------------------------------------------------------------- items
for item in ${ITEMS//,/ }; do
  [ "$STOPPED" = 1 ] && { echo "  skip  item $item (stopped)"; continue; }
  echo "== item $item"
  case "$item" in
    pod1)
      SPEC=()
      for sd in ${POD1_SPECIALIST_SEEDS:-0 1 2}; do
        SPEC+=("$EST_unet unet_seed$sd $P/11_unet.sh $sd" "$EST_det det_A_seed$sd $P/12_detector.sh $sd")
      done
      [ "$SCHEDULE" = concurrent ] && bg_chain "${SPEC[@]}"
      wait_model
      if ! fg smoke "$EST_smoke" bash "$P/03_smoke.sh"; then
        [ -f run/STATUS ] && say "$(cat run/STATUS)"
        collect; status "STOPPED after the smoke stage failed"; exit 1
      fi
      if [ "$DRY" != 1 ] && [ -s run/s_per_step.txt ]; then
        SPS=$(cat run/s_per_step.txt); EST_stage=$(fsec "1200 * $SPS + 600")
        EST_stage_bg=$(fsec "1200 * $SPS * $SLOWDOWN + 600")
        say "measured s/step $SPS -> stage $(hm "$EST_stage")"
      fi
      fg coords "$EST_coords" bash "$P/05_coords.sh" || true
      zs() { fg zeroshot_val "$EST_zeroshot" bash "$P/10_zeroshot.sh" || true; }
      if [ "$SCHEDULE" = sequential ]; then
        zs
        # specialists first, but never at the cost of the VLM run (both stages, 6 inferences,
        # choose, analysis): a specialist that would crowd it out is deferred
        KEEP_FOR=$((2 * EST_stage + 6 * EST_infer + EST_choose + EST_analyze)) fg_chain "${SPEC[@]}"
        two_stage vlm_a_seed0 "$EST_stage" "$EST_stage" "$EST_infer" "1 2 3" "4 5 6" || true
      else
        AFTER_STAGE1=zs two_stage vlm_a_seed0 "$EST_stage_bg" "$EST_stage" "$EST_infer" "1 2 3" "4 5 6" || true
      fi
      fg choose_main "$EST_choose" bash "$P/14_choose_main.sh" || true
      wait_bg
      fg analyze_val "$EST_analyze" bash "$P/15_analyze_val_pod.sh" || true;;
    fold:*)
      k="${item#fold:}"
      fg folds "$EST_folds" bash "$P/06_folds.sh" || { collect; exit 1; }
      FSPEC=("$EST_det fold${k}_det_seed0 $P/12_detector.sh 0 --fold $k"
             "$EST_unet fold${k}_unet_seed0 $P/11_unet.sh 0 --fold $k")
      if [ "$SCHEDULE" = sequential ]; then
        fg_chain "${FSPEC[@]}"; wait_model
        two_stage "vlm_a_fold$k" "$EST_fstage" "$EST_fstage" "$EST_finfer" "3" "6" || true
      else
        bg_chain "${FSPEC[@]}"; wait_model
        two_stage "vlm_a_fold$k" "$EST_fstage_bg" "$EST_fstage" "$EST_finfer" "3" "6" || true
      fi
      wait_bg;;
    mergecheck)    # optional: merged vs unmerged LoRA on 200 fixed validation queries
      wait_model
      fg mergecheck "${EST_mergecheck:-900}" bash "$P/16_mergecheck.sh" || true;;
    specialists)   # detector and U-Net seeds given by $SPECIALIST_SEEDS (default 1 2)
      SP=()
      for sd in ${SPECIALIST_SEEDS:-1 2}; do
        SP+=("$EST_det det_A_seed$sd $P/12_detector.sh $sd" "$EST_unet unet_seed$sd $P/11_unet.sh $sd")
      done
      fg_chain "${SP[@]}";;
    vt)    wait_model; two_stage vlm_a_vt "$EST_vtstage" "$EST_vtstage" "$EST_infer" "3" "6" || true;;
    vt_seed1)   # optional second seed of the vision-tower recipe, same schedule as vt
           wait_model; two_stage vlm_a_vt_seed1 "$EST_vtstage" "$EST_vtstage" "$EST_infer" "3" "6" || true;;
    seed1) wait_model; two_stage vlm_a_seed1 "$EST_stage" "$EST_stage" "$EST_infer" "3" "6" || true;;
    b)     wait_model; two_stage vlm_b "$EST_stage" "$EST_stage" "$EST_infer" "3" "6" || true;;
    c)
      fg det_B100_seed0 "$EST_det" bash "$P/12_detector.sh" 0 --patients-first 100 || true
      fg pseudolabels "$EST_pseudo" bash "$P/13_pseudolabels.sh" || true
      if [ "$DRY" = 1 ] || mark_done pseudolabels; then
        wait_model; two_stage vlm_c "$EST_stage" "$EST_stage" "$EST_infer" "3" "6" || true
      else
        say "no pseudo-labels: VLM-C skipped"
      fi;;
    *) echo "unknown item $item" >&2; exit 2;;
  esac
done
wait_bg
if [ "$DRY" = 1 ]; then
  echo "  end of plan at T+$(hm $((SIM - T0))); deadline T+$(hm $((DEADLINE - T0)))"
  exit 0
fi
collect
status "FINISHED items ${ITEMS}$([ "$STOPPED" = 1 ] && echo ' (stopped early by the deadline)'); done: $(find run/markers -name '*.done' -printf '%f ' | sed 's/\.done//g'); failed: $(find run/markers -name '*.failed' -printf '%f ' | sed 's/\.failed//g')"
say "session finished; markers: $(find run/markers -type f -printf '%f ' | sort)"
