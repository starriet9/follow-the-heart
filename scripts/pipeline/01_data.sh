#!/usr/bin/env bash
# Stage 01: CAMUS training + validation patients only (the test split is never fetched).
# Primary source: the public CAMUS server (scripts/download_camus.py, train+val by default).
# Fallback: an uploaded tarball of the local train+val copy (FTH_CAMUS_TARBALL, default
# upload/camus_trainval.tar). Afterwards: check that exactly the train+val patients are present and
# write a sha256 manifest of every file (run/out/camus_sha256.txt).
set -euo pipefail
# shellcheck source=scripts/pipeline/lib.sh
source "$(dirname "$0")/lib.sh"

body() {
  local tb="${FTH_CAMUS_TARBALL:-upload/camus_trainval.tar}"
  if [ "${FTH_CAMUS_SOURCE:-server}" = "tarball" ] && [ -f "$tb" ]; then
    mkdir -p data/camus && tar -xf "$tb" -C data/camus
  elif ! "$PY" -I scripts/download_camus.py --out data/camus --threads 16; then
    echo "download failed; trying tarball $tb"
    [ -f "$tb" ] || { echo "no tarball at $tb"; exit 1; }
    mkdir -p data/camus && tar -xf "$tb" -C data/camus
  fi
  "$PY" -I scripts/pipeline/verify_camus.py --root data/camus --out "$RUN/out/camus_sha256.txt"
}
stage data body
