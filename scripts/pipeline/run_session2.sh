#!/usr/bin/env bash
# Session-2 orchestrator: the single test-set run (inference only, after the freeze).
#
# Usage (from the repository root; the operator sets FTH_UNSEAL_TEST=1 explicitly):
#   FTH_UNSEAL_TEST=1 bash scripts/pipeline/run_session2.sh [--deadline EPOCH] [--only JOB,...]
#   DRY_RUN=1 bash scripts/pipeline/run_session2.sh [...]       # plan only; runs nothing
#   FTH_STOP_AFTER_PREFLIGHT=1 bash scripts/pipeline/run_session2.sh [--deadline EPOCH]
#       rehearsal on a real pod before the freeze, WITHOUT FTH_UNSEAL_TEST: setup, model, weights
#       verification and the pre-flight check, then STATUS "REHEARSAL FINISHED: preflight
#       passed|failed ...", collect, exit (0 passed, 1 failed); no test-split stage is reached
#       (40/41/42-test/44 also refuse in this mode). FTH_UNSEAL_TEST=1 with it is refused.
# Requires PRESPEC.frozen (freeze commit hash), a non-draft PRESPEC.md, weights.sha256 and the
# weights under run/weights/. Stages: setup -> model (background) -> verify weights -> pre-flight
# check on validation frames (39_preflight.sh; on failure the session stops here, before any test
# file is fetched, with "PREFLIGHT FAILED ..." in run/STATUS) -> test data -> test prep ->
# inference jobs in JOBS order (each exactly once) -> collect. A job runs only if
# its weights are listed in weights.sha256 and it fits before the deadline (a job that does not fit
# is skipped and the next, possibly shorter, one is tried); results are collected after every job.
set -euo pipefail

# ---------------------------------------------------------------- editable plan
# The order of PRESPEC section 3 ("Order of the test session"): VLM-A at 6 and at 3 epochs,
# detector, U-Net, VLM-A-vt at 6 and at 3 epochs, zero-shot (its warp queries right after, by the
# zero-shot rule), detector and U-Net seeds 1 and 2, VLM-A seed 1, VLM-A-vt seed 1 if trained, the
# label-source arms (optional arms run only if their weights are listed), then the display-only
# clips (preparation and inference; VLM-A and VLM-A-vt at the main length, detector, U-Net,
# zero-shot) last. The prior is image-blind and needs no inference (analysis
# only).
# shellcheck disable=SC2206
plan_jobs() {
  JOBS=(vlm_a_ep6 vlm_a_ep3 detector unet vlm_a_vt_ep6 vlm_a_vt_ep3 zeroshot zeroshot_warp
        detector_seed1 detector_seed2 unet_seed1 unet_seed2
        vlm_a_seed1_ep6 vlm_a_seed1_ep3 vlm_a_vt_seed1_ep6 vlm_a_vt_seed1_ep3
        vlm_b_ep6 vlm_b_ep3 vlm_c_ep6 vlm_c_ep3 detector_b100
        clips_prep clips:vlm_a clips:vlm_a_vt clips:detector clips:unet clips:zeroshot)
}
# ---------------------------------------------------------------- estimates (seconds)
P="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$P/../.." && pwd)"
cd "$REPO"
fsec() { awk "BEGIN { printf \"%d\", ($1) + 0.5 }"; }
N_CLIP_Q=${N_CLIP_Q:-1114}   # clip queries (validation: 27 clips, 557 frames, 2 structures)
EST_setup=${EST_setup:-900}
EST_model=${EST_model:-900}
EST_verify=${EST_verify:-120}
# pre-flight: 50 validation patients (download + check ~180 s, prep ~60 s), 200 queries per arm
# for VLM-A at both lengths (model load ~120 s each), detector and U-Net (~90 s each)
EST_preflight=${EST_preflight:-$(fsec "180 + 60 + 2 * (200 * 0.26 + 120) + 2 * 90 + 30")}
EST_test_data=${EST_test_data:-600}
EST_test_prep=${EST_test_prep:-300}
EST_vlm=${EST_vlm:-$(fsec "1600 * 0.26 + 120")}          # pilot: 0.25 s/query, batch 12
EST_zeroshot=${EST_zeroshot:-$(fsec "800 * 0.57 + 60")}  # pilot: 0.56 s/query
EST_zswarp=${EST_zswarp:-$(fsec "800 * 0.57 + 60")}      # only if the rule allows (<= 2 chambers)
EST_det=${EST_det:-300}
EST_unet=${EST_unet:-180}
EST_clip_vlm=${EST_clip_vlm:-$(fsec "$N_CLIP_Q * 0.26 + 120")}
EST_clip_zs=${EST_clip_zs:-$(fsec "$N_CLIP_Q * 0.57 + 60")}
EST_clip_det=${EST_clip_det:-180}
EST_clip_unet=${EST_clip_unet:-120}
EST_clips_prep=${EST_clips_prep:-120}
RESERVE=${RESERVE:-600}

DEADLINE=""; ONLY=""
while [ $# -gt 0 ]; do
  case "$1" in
    --deadline) DEADLINE="$2"; shift 2;;
    --only) ONLY="$2"; shift 2;;
    *) echo "unknown argument $1" >&2; exit 2;;
  esac
done
T0=$(date +%s)
DEADLINE="${DEADLINE:-$((T0 + 14400))}"   # default: 4 h from now
DRY="${DRY_RUN:-0}"
SIM=$T0
now() { if [ "$DRY" = 1 ]; then echo "$SIM"; else date +%s; fi; }
hm() { local s=$(( $1 < 0 ? 0 : $1 )); printf '%d:%02d' $((s / 3600)) $(((s % 3600) / 60)); }
fits() { [ $(( $(now) + $1 + RESERVE )) -le "$DEADLINE" ]; }
say() { echo "[session2 $(date -u +%H:%M:%S)] $*"; }
final_status() {   # a terminal status (finish.sh reads it): the session ended here
  status "$*"; TERMINAL=1
}
status() {   # one-line status for the operator's watchdog (run/STATUS, copied to run/out)
  [ "$DRY" = 1 ] && return 0
  echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" > run/STATUS; cp run/STATUS run/out/STATUS 2> /dev/null || true
}
selected() { [ -z "$ONLY" ] && return 0; case ",$ONLY," in *",$1,"*) return 0;; *) return 1;; esac; }
collect() { [ "$DRY" = 1 ] || bash "$P/43_collect_test.sh" || say "collect failed (continuing)"; }
arm_w() { grep -v '^#' "$P/arms.tsv" | awk -v a="$1" -F'\t' '$1 == a { print $3 }'; }
listed() {   # listed ARM: its weights are in weights.sha256 (dry run without a manifest: yes)
  local w; w=$(arm_w "$1")
  [ "$w" = - ] && return 0
  [ -n "$w" ] || return 1
  if [ ! -f weights.sha256 ]; then [ "$DRY" = 1 ]; return; fi
  awk '{ print $2 }' weights.sha256 | sed 's/^\*//' | grep -q -e "^$w\$" -e "^$w/"
}

fg() {   # fg NAME EST CMD...  (NOFIT=1 if it was not started because it does not fit in time)
  local name="$1" est="$2"; shift 2
  NOFIT=0
  if ! fits "$est"; then
    echo "  skip  $name: needs $(hm "$est"), deadline in $(hm $((DEADLINE - $(now) - RESERVE))) (after reserve)"
    NOFIT=1; return 1
  fi
  if [ "$DRY" = 1 ]; then
    printf '  T+%-6s %-28s %6s  -> T+%s\n' "$(hm $((SIM - T0)))" "$name" "$(hm "$est")" "$(hm $((SIM + est - T0)))"
    SIM=$((SIM + est)); return 0
  fi
  say "stage $name (projected $(hm "$est"))"
  if "$@"; then collect; return 0; fi
  collect; say "stage $name failed"; return 1
}

job_est() {
  case "$1" in
    clips:zeroshot) echo "$EST_clip_zs";;
    clips:detector) echo "$EST_clip_det";;
    clips:unet) echo "$EST_clip_unet";;
    clips:vlm_a|clips:vlm_a_vt) echo "$EST_clip_vlm";;
    zeroshot) echo "$EST_zeroshot";;
    zeroshot_warp) echo "$EST_zswarp";;
    detector*) echo "$EST_det";;
    unet*) echo "$EST_unet";;
    *) echo "$EST_vlm";;
  esac
}

REH="${FTH_STOP_AFTER_PREFLIGHT:-0}"
if [ "$REH" = 1 ] && [ "${FTH_UNSEAL_TEST:-}" = 1 ]; then
  echo "refusing: FTH_STOP_AFTER_PREFLIGHT=1 (rehearsal) together with FTH_UNSEAL_TEST=1"; exit 1
fi
echo "session 2: deadline T+$(hm $((DEADLINE - T0))), only=${ONLY:-all}, dry_run=$DRY$( [ "$REH" = 1 ] && echo ', REHEARSAL (stops after the pre-flight)')"
if [ "$DRY" != 1 ]; then
  # shellcheck source=scripts/pipeline/lib.sh
  source "$P/lib.sh"
  if [ "$REH" = 1 ]; then say "REHEARSAL: no test data will be fetched"; else require_unsealed; fi
  # any other end (an early exit, a failed stage, a signal) leaves a terminal STATUS as well
  TERMINAL=0
  on_exit() {
    local rc=$?
    [ "$TERMINAL" = 1 ] || status "session 2 STOPPED (exit $rc) before finishing; see run_session2.out"
  }
  trap on_exit EXIT
fi
# ---- preconditions, all checked before anything irreversible (the test data are fetched only
# after every one of them holds)
if [ -f results/main_recipe.json ]; then
  MAIN=$(python3 -I -c 'import json; print(int(json.load(open("results/main_recipe.json"))["main_epochs"]))')
elif [ "$DRY" = 1 ]; then
  MAIN=6; echo "  (results/main_recipe.json not found: plan shown for main = 6 epochs)"
else
  say "results/main_recipe.json missing (it is part of the frozen tree)"; exit 1
fi
if [ -f weights.sha256 ]; then
  if [ "$DRY" = 1 ]; then
    python3 -I "$P/check_required_arms.py" --manifest weights.sha256 || exit 1
  else
    python3 -I "$P/check_required_arms.py" --manifest weights.sha256 --weights run/weights \
      || { say "required arms incomplete: the test data are not fetched"; exit 1; }
  fi
elif [ "$DRY" != 1 ]; then
  say "weights.sha256 missing"; exit 1
else
  echo "  (weights.sha256 not found: required arms not checked in this dry run)"
fi
fg setup "$EST_setup" bash "$P/00_setup.sh" || exit 1
if [ "$DRY" = 1 ]; then
  printf '  T+%-6s %-28s %6s  -> T+%s   [background]\n' "$(hm $((SIM - T0)))" model "$(hm "$EST_model")" "$(hm $((SIM + EST_model - T0)))"
  MODEL_END=$((SIM + EST_model))
else
  bash "$P/04_model.sh" > /dev/null 2>&1 &
  MODEL_PID=$!
fi
fg weights_verified "$EST_verify" bash "$P/42_test_infer.sh" verify || { collect; exit 1; }
if [ "$DRY" = 1 ]; then
  [ "$SIM" -ge "$MODEL_END" ] || SIM=$MODEL_END
else
  wait "$MODEL_PID" || true
  [ -f run/markers/model.done ] || { say "model download failed: the test data are not fetched"; collect; exit 1; }
fi
status "pre-flight check running"
if ! fg preflight "$EST_preflight" bash "$P/39_preflight.sh"; then
  msg=$(python3 -I -c 'import json; print(json.load(open("run/out/preflight.json"))["status"])' 2> /dev/null \
        || echo "PREFLIGHT FAILED: see run/logs/preflight*.log")
  case "$msg" in PREFLIGHT\ FAILED*) ;; *) msg="PREFLIGHT FAILED: $msg";; esac
  if [ "$REH" = 1 ]; then msg="REHEARSAL FINISHED: preflight failed: ${msg#PREFLIGHT FAILED: }"; fi
  final_status "$msg"; say "$msg; the test data are not fetched"; collect; exit 1
fi
if [ "$REH" = 1 ]; then   # rehearsal: stop here, before any test-split stage
  if [ "$DRY" = 1 ]; then echo "  REHEARSAL: the plan ends after the pre-flight (no test data)"; exit 0; fi
  msg=$(python3 -I -c 'import json; print(json.load(open("run/out/preflight.json"))["status"])')
  final_status "REHEARSAL FINISHED: preflight passed: ${msg#PREFLIGHT PASSED: }"
  say "REHEARSAL FINISHED: preflight passed; no test data fetched"; collect; exit 0
fi
[ "$DRY" = 1 ] || status "$(python3 -I -c 'import json; print(json.load(open("run/out/preflight.json"))["status"])')"
fg test_data "$EST_test_data" bash "$P/40_test_data.sh" || { collect; exit 1; }
fg test_prep "$EST_test_prep" bash "$P/41_test_prep.sh" || { collect; exit 1; }
plan_jobs "$MAIN"
echo "  prior: image-blind, no inference (analysis only); main training length: $MAIN epochs"
# PRESPEC section 3: if the session ends early, later items are the ones missing. The loop stops
# at the first job that does not fit in time (a job whose weights are not listed is skipped);
# every job from there on is named as not run for time.
NOT_RUN=(); FAILED=(); NOT_STARTED=()
for i in "${!JOBS[@]}"; do
  j="${JOBS[$i]}"
  selected "$j" || continue
  arm="${j#clips:}"; [ "$j" = zeroshot_warp ] && arm=zeroshot
  case "$arm" in vlm_a|vlm_a_vt) arm="${arm}_ep$MAIN";; esac   # clip arms at the main length
  if [ "$j" != clips_prep ] && ! listed "$arm"; then
    echo "  skip  $j (weights not listed in weights.sha256)"; continue
  fi
  case "$j" in
    clips:*) if [ "$DRY" != 1 ] && [ ! -f run/markers/test_clips_prep.done ]; then
               echo "  skip  $j (clip preparation not done)"; NOT_STARTED+=("$j"); continue; fi;;
  esac
  rc=0
  if [ "$j" = clips_prep ]; then   # display-only clips: non-fatal, own marker
    fg test_clips_prep "$EST_clips_prep" bash "$P/44_test_clips_prep.sh" || rc=1
  else
    fg "test_${j/:/_}" "$(job_est "$j")" bash "$P/42_test_infer.sh" "$j" || rc=1
  fi
  [ "$rc" = 1 ] && [ "$NOFIT" != 1 ] && FAILED+=("$j")
  if [ "$NOFIT" = 1 ]; then
    for k in "${JOBS[@]:$i}"; do
      selected "$k" || continue
      a="${k#clips:}"; [ "$k" = zeroshot_warp ] && a=zeroshot
      case "$a" in vlm_a|vlm_a_vt) a="${a}_ep$MAIN";; esac
      if [ "$k" = clips_prep ] || listed "$a"; then NOT_RUN+=("$k"); fi
    done
    echo "  STOP  at $j: not enough time; not run for time: ${NOT_RUN[*]}"
    break
  fi
done
if [ "${#NOT_RUN[@]}" -gt 0 ]; then FIN="session 2 finished; not run for time: ${NOT_RUN[*]}"
else FIN="session 2 finished; no job skipped for time"; fi
FIN="$FIN; failed: ${FAILED[*]:-none}; not started: ${NOT_STARTED[*]:-none}"
[ "$DRY" = 1 ] && { echo "  $FIN"; echo "  end of plan at T+$(hm $((SIM - T0))); deadline T+$(hm $((DEADLINE - T0)))"; exit 0; }
final_status "$FIN"
say "$FIN"
collect
say "session finished; markers: $(find run/markers -type f -printf '%f ' | sort)"
