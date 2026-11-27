#!/usr/bin/env bash
# Stage 43 (session 2): collect test outputs into run/out (predictions, derived test files,
# logs, timings, sha256 lists). Uploaded weights are not re-hashed (they were verified against
# weights.sha256). Safe to run any time.
set -euo pipefail
# shellcheck source=scripts/pipeline/lib.sh
source "$(dirname "$0")/lib.sh"
mkdir -p "$RUN/out/derived"
for f in index_test.json warp_truth_test.json clips_meta_test.json; do
  [ -f "data/derived/$f" ] && cp -p "data/derived/$f" "$RUN/out/derived/"
done
FTH_COLLECT_WEIGHTS=0 bash "$(dirname "$0")/30_collect.sh"
