#!/usr/bin/env bash
# Stage 30: collect results incrementally (safe to run any time, also concurrently: uses a lock).
# run/out/: logs, timings, versions, configs, predictions, summaries, SHA256SUMS.
# run/weights/: LoRA adapters (weights + config per checkpoint), detector and U-Net weights,
# WEIGHTS_SHA256SUMS. Nothing outside run/ is modified. A checkpoint folder still being written
# (no trainer_state.json yet) is skipped in this pass. FTH_COLLECT_NOLOCK=1: the caller already
# holds run/.collect.lock (fetch scripts hold it across collect + tar).
set -euo pipefail
# shellcheck source=scripts/pipeline/lib.sh
source "$(dirname "$0")/lib.sh"

collect() {
  mkdir -p "$RUN/out/logs" "$RUN/out/configs"
  cp -p "$RUN"/logs/*.log "$RUN/out/logs/" 2>/dev/null || true
  [ -f "$RUN/timings.tsv" ] && cp -p "$RUN/timings.tsv" "$RUN/out/"
  cp -p configs/lf/*.yaml "$RUN/out/configs/"
  ls "$RUN/markers" > "$RUN/out/markers.txt" 2>/dev/null || true
  local ck d
  for ck in "$RUN"/vlm/*/checkpoint-*; do
    # a checkpoint still being written is skipped in this pass: the trainer writes
    # trainer_state.json after the adapter files
    [ -f "$ck/adapter_model.safetensors" ] && [ -f "$ck/adapter_config.json" ] \
      && [ -f "$ck/trainer_state.json" ] || continue
    d="$RUN/weights/vlm/$(basename "$(dirname "$ck")")/$(basename "$ck")"
    if [ ! -f "$d/adapter_model.safetensors" ] || ! cmp -s "$ck/adapter_model.safetensors" "$d/adapter_model.safetensors"; then
      mkdir -p "$d"
      cp -p "$ck/adapter_model.safetensors" "$ck/adapter_config.json" "$d/" || continue
    fi
  done
  # always refresh the checksum lists (a file vanishing meanwhile does not stop the refresh)
  (cd "$RUN/out" && { find . -type f ! -name SHA256SUMS ! -name SHA256SUMS.tmp -print0 | sort -z \
     | xargs -0 -r sha256sum > SHA256SUMS.tmp || true; } && mv -f SHA256SUMS.tmp SHA256SUMS)
  if [ "${FTH_COLLECT_WEIGHTS:-1}" = 1 ]; then
    (cd "$RUN/weights" && { find . -type f ! -name WEIGHTS_SHA256SUMS ! -name WEIGHTS_SHA256SUMS.tmp -print0 \
       | sort -z | xargs -0 -r sha256sum > WEIGHTS_SHA256SUMS.tmp || true; } \
       && mv -f WEIGHTS_SHA256SUMS.tmp WEIGHTS_SHA256SUMS)
  fi
}

if command -v flock > /dev/null && [ "${FTH_COLLECT_NOLOCK:-0}" != 1 ]; then
  exec 9> "$RUN/.collect.lock"
  # wait at most 60 s (a fetch may hold the lock); the next collect catches up
  flock -w 60 9 || { echo "collect: lock busy for 60 s, skipped this time" >&2; exit 0; }
fi
collect
