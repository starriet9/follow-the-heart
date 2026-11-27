#!/usr/bin/env bash
# Stage 40 (session 2): the 50 test patients (ED/ES images and masks, cfg, half-sequences).
# Refuses unless the operator set FTH_UNSEAL_TEST=1, PRESPEC.frozen holds the freeze commit hash
# and PRESPEC.md is no longer a draft. Source: the public CAMUS server (test lists + test patients
# only); fallback: FTH_CAMUS_TEST_TARBALL (default upload/camus_test.tar). Writes a sha256
# manifest (run/out/camus_test_sha256.txt).
set -euo pipefail
# shellcheck source=scripts/pipeline/lib.sh
source "$(dirname "$0")/lib.sh"
refuse_in_rehearsal
require_unsealed

body() {
  local tb="${FTH_CAMUS_TEST_TARBALL:-upload/camus_test.tar}"
  if [ "${FTH_CAMUS_SOURCE:-server}" = "tarball" ] && [ -f "$tb" ]; then
    mkdir -p data/camus && tar -xf "$tb" -C data/camus
  elif ! "$PY" -I scripts/download_camus.py --out data/camus --include-test \
       --patient-splits test --threads 16; then
    echo "download failed; trying tarball $tb"
    [ -f "$tb" ] || { echo "no tarball at $tb"; exit 1; }
    mkdir -p data/camus && tar -xf "$tb" -C data/camus
  fi
  "$PY" -I scripts/pipeline/verify_camus.py --root data/camus --split test \
    --out "$RUN/out/camus_test_sha256.txt"
}
# a start marker before any download: a session finished while this stage runs counts as having
# reached the test data (finish.sh, launch_session2.sh)
touch "$RUN/markers/test_data.started"
stage test_data body
