# Shared helpers for the session-1 stage scripts (sourced, not executed).
# Layout (all relative to the repository root, which is the working directory):
#   run/markers/<stage>.done|.failed   stage markers (a .done stage is skipped when re-run)
#   run/timings.tsv                     stage, start, end, seconds (UTC epoch seconds)
#   run/logs/<stage>.log                one log per stage
#   run/out/                            small results (predictions, logs, summaries, sha256)
#   run/weights/                        adapters, detector and U-Net weights (not released)
#   run/vlm/<run>/                      LLaMA-Factory output directories
# Environment (all optional): FTH_PY (python of the run venv), FTH_MODEL_PATH (local snapshot of
# the base model; default: read from run/model_path.txt written by 00_setup.sh).
# shellcheck shell=bash disable=SC2034

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"
RUN="run"
mkdir -p "$RUN/markers" "$RUN/logs" "$RUN/out/preds" "$RUN/weights" "$RUN/vlm"
export HF_HOME="$REPO/data/cache" TORCH_HOME="$REPO/data/cache"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 HF_HUB_DISABLE_XET=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
PY="${FTH_PY:-$RUN/venv/bin/python}"
LFCLI="${FTH_LFCLI:-$RUN/venv/bin/llamafactory-cli}"
MODEL_ID="Qwen/Qwen2.5-VL-7B-Instruct"
# The revision used by the validation pilot; 00_setup.sh downloads exactly this one.
MODEL_REVISION="${FTH_MODEL_REVISION:-cc594898137f460bfe9f0759e9844b3ce807cfb5}"

log() { echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" | tee -a "$RUN/logs/pipeline.log" >&2; }

model_path() {
  if [ -n "${FTH_MODEL_PATH:-}" ]; then echo "$FTH_MODEL_PATH"; return; fi
  if [ -s "$RUN/model_path.txt" ]; then cat "$RUN/model_path.txt"; return; fi
  echo "model path unknown: run 00_setup.sh first" >&2
  return 1
}

is_done() { [ -f "$RUN/markers/$1.done" ]; }

# stage NAME CMD...: skip if done; else run CMD with stdout/stderr to run/logs/NAME.log, write the
# marker and a timing line. Returns CMD's exit status (a failure leaves NAME.failed).
# Call it as a plain command, never under if / || / && / ! : there bash ignores set -e inside the
# body (even in its subshell), so a failing middle command would not stop it. stage refuses such
# a call (exit status 2). To act on the result: set +e; stage NAME body; rc=$?; set -e.
stage() {
  local _probe _had_e=0
  case $- in *e*) _had_e=1;; esac      # the caller's errexit setting is restored on return
  set +e; _probe=$( set -e; false; echo ignored )
  [ "$_had_e" = 1 ] && set -e
  if [ -n "$_probe" ]; then
    echo "stage $1: called under if/||/&&/!, where set -e does not apply in its body; refusing" >&2
    return 2
  fi
  # locals are prefixed: bash scoping is dynamic, so a plain `name` here would hide a
  # variable of the same name used inside the stage body
  local _sn="$1"; shift
  if is_done "$_sn"; then log "skip $_sn (done)"; return 0; fi
  rm -f "$RUN/markers/$_sn.failed"
  local _t0 _t1 _rc
  _t0=$(date +%s)
  log "start $_sn"
  set +e
  ( set -euo pipefail; "$@" ) >> "$RUN/logs/$_sn.log" 2>&1
  _rc=$?
  [ "$_had_e" = 1 ] && set -e
  _t1=$(date +%s)
  printf '%s\t%s\t%s\t%s\t%s\n' "$_sn" "$_t0" "$_t1" "$((_t1 - _t0))" "$_rc" >> "$RUN/timings.tsv"
  if [ "$_rc" -eq 0 ]; then
    touch "$RUN/markers/$_sn.done"; log "done $_sn ($((_t1 - _t0)) s)"
  else
    touch "$RUN/markers/$_sn.failed"; log "FAILED $_sn (rc $_rc, $((_t1 - _t0)) s); see $RUN/logs/$_sn.log"
  fi
  return "$_rc"
}

sha256_of() { sha256sum "$1" | cut -d' ' -f1; }

# ---------------------------------------------------------------- session 2 (single test run)
# require_unsealed: the operator must set FTH_UNSEAL_TEST=1 explicitly, PRESPEC.frozen must hold
# the freeze commit hash (40 hex characters), and PRESPEC.md must no longer say DRAFT.
require_unsealed() {
  if [ "${FTH_UNSEAL_TEST:-}" != 1 ]; then
    echo "refusing: FTH_UNSEAL_TEST=1 must be set explicitly by the operator"; return 1
  fi
  if ! grep -Eqx '[0-9a-f]{40}' PRESPEC.frozen 2> /dev/null; then
    echo "refusing: PRESPEC.frozen with the freeze commit hash is missing or malformed"; return 1
  fi
  if [ ! -f PRESPEC.md ] || grep -q 'Status: DRAFT' PRESPEC.md; then
    echo "refusing: PRESPEC.md is missing or still a draft"; return 1
  fi
}

# Rehearsal mode (FTH_STOP_AFTER_PREFLIGHT=1, never together with FTH_UNSEAL_TEST=1): a real
# pod runs setup, model, weights verification and the pre-flight check, and stops there.
# require_preflight_allowed: those steps run in the unsealed test session or in rehearsal mode.
require_preflight_allowed() {
  if [ "${FTH_STOP_AFTER_PREFLIGHT:-0}" = 1 ]; then
    if [ "${FTH_UNSEAL_TEST:-}" = 1 ]; then
      echo "refusing: FTH_STOP_AFTER_PREFLIGHT=1 (rehearsal) together with FTH_UNSEAL_TEST=1"
      return 1
    fi
    return 0
  fi
  require_unsealed
}
# refuse_in_rehearsal: every stage that touches the test split refuses in rehearsal mode
refuse_in_rehearsal() {
  if [ "${FTH_STOP_AFTER_PREFLIGHT:-0}" = 1 ]; then
    echo "refusing: rehearsal mode (FTH_STOP_AFTER_PREFLIGHT=1) never runs a test-split stage"
    return 1
  fi
}

# main_epochs: training length of the main VLM arms (results/main_recipe.json; required)
main_epochs() {
  "$PY" -I -c 'import json; print(int(json.load(open("results/main_recipe.json"))["main_epochs"]))'
}

# arms.tsv rows (comments skipped): ARM KIND WEIGHTS VAL_STEM CLIP TEST
arms_rows() { grep -v '^#' "$REPO/scripts/pipeline/arms.tsv" | grep -v '^[[:space:]]*$'; }
arm_field() {  # arm_field ARM COLUMN(1-6)
  arms_rows | awk -v a="$1" -v c="$2" -F'\t' '$1 == a { print $c }'
}
