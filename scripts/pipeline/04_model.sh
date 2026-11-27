#!/usr/bin/env bash
# Stage 04: download the base model at the pinned revision into $HF_HOME and record its local
# snapshot path (run/model_path.txt) and revision (run/out/model_revision.txt).
set -euo pipefail
# shellcheck source=scripts/pipeline/lib.sh
source "$(dirname "$0")/lib.sh"

body() {
  "$PY" -I -c "
from huggingface_hub import snapshot_download
print(snapshot_download('$MODEL_ID', revision='$MODEL_REVISION', max_workers=8))
" > "$RUN/model_path.txt.tmp"
  tail -n 1 "$RUN/model_path.txt.tmp" > "$RUN/model_path.txt"
  rm -f "$RUN/model_path.txt.tmp"
  local p
  p=$(cat "$RUN/model_path.txt")
  [ -f "$p/config.json" ]
  case "$p" in *"/snapshots/$MODEL_REVISION") ;; *) echo "unexpected snapshot path $p"; exit 1;; esac
  echo "$MODEL_ID $MODEL_REVISION" > "$RUN/out/model_revision.txt"
  echo "$MODEL_REVISION" > "$p/.fth_revision" 2>/dev/null || true
}
stage model body
