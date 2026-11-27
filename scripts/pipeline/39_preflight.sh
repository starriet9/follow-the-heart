#!/usr/bin/env bash
# Stage 39 (session 2): pre-flight check on the test machine (PRESPEC section 3), before any test
# file is downloaded. Do the frozen code and the uploaded, sha256-verified weights reproduce the
# session-1 validation boxes?
#   1. preflight_data: the validation patients only (public CAMUS server, or the fallback tarball
#      FTH_CAMUS_VAL_TARBALL, default upload/camus_val.tar) into data/preflight/camus, checked
#      (exactly the validation patients, no test list), indexed and prepared into
#      data/preflight/prep with the frozen prep code (the test-session tree data/camus and
#      data/prep is not touched). Queries: the clean LV and LA queries of the first 25 patients of
#      the validation list (run/preflight_queries_val.json).
#   2. preflight_<arm> for vlm_a_ep3, vlm_a_ep6, detector, unet: 42_test_infer.sh preflight:<arm>
#      (the code path of the test inference, pointed at these queries).
#   3. preflight: scripts/pipeline/preflight_compare.py against the session-1 validation files
#      uploaded with the weights (run/weights/preflight_ref/<stem>_val.jsonl, listed in
#      weights.sha256 and re-verified here) -> run/out/preflight.json and its status line.
# Exit 1 if anything fails; run_session2.sh then stops before 40_test_data.sh.
set -euo pipefail
# shellcheck source=scripts/pipeline/lib.sh
source "$(dirname "$0")/lib.sh"
require_preflight_allowed   # the test session, or a rehearsal (FTH_STOP_AFTER_PREFLIGHT=1)
PF=data/preflight
ARMS=(vlm_a_ep3 vlm_a_ep6 detector unet)
N_PATIENTS="${FTH_PREFLIGHT_PATIENTS:-25}"
mkdir -p "$RUN/out/preflight"

data_body() {
  local tb="${FTH_CAMUS_VAL_TARBALL:-upload/camus_val.tar}"
  rm -rf "$PF"; mkdir -p "$PF/camus" "$PF/derived"
  if [ "${FTH_CAMUS_SOURCE:-server}" = "tarball" ] && [ -f "$tb" ]; then
    tar -xf "$tb" -C "$PF/camus"
  elif ! "$PY" -I scripts/download_camus.py --out "$PF/camus" --patient-splits val --threads 16; then
    echo "download failed; trying tarball $tb"
    [ -f "$tb" ] || { echo "no tarball at $tb"; exit 1; }
    rm -rf "$PF/camus"; mkdir -p "$PF/camus"; tar -xf "$tb" -C "$PF/camus"
  fi
  "$PY" -I scripts/pipeline/verify_camus.py --root "$PF/camus" --split val \
    --out "$RUN/out/preflight/camus_val_sha256.txt"
  "$PY" -I scripts/build_index.py --root "$PF/camus" --split val --out "$PF/derived/index_val.json"
  "$PY" -I scripts/prep_data.py --root "$PF/camus" --split val --out "$PF/prep" \
    --derived "$PF/derived" --index "$PF/derived/index_val.json"
  "$PY" -I - "$PF" "$N_PATIENTS" "$RUN/preflight_queries_val.json" <<'PY'
import hashlib, json, os, sys
from fth.io import load_split
pf, n, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
pids = load_split(os.path.join(pf, "camus"))["val"][:n]
q = [x for x in json.load(open(os.path.join(pf, "prep", "queries_val.json")))
     if x["pid"] in set(pids) and x["cond"] == "clean" and x["struct"] in ("lv", "la")]
json.dump(q, open(out, "w"))
exp = json.load(open("scripts/pipeline/expected_prep_hashes.json"))["hashes"]
h = {f: hashlib.sha256(open(os.path.join(pf, "prep", f), "rb").read()).hexdigest()
     for f in ("queries_val.json", "det_val.json")}
info = {"patients": pids, "n_queries": len(q),
        "prep_hashes_vs_session1 (information)": {f: "MATCH" if exp.get(f) == v else "DIFFERS"
                                                  for f, v in h.items()}}
json.dump(info, open(os.path.join(os.path.dirname(out), "out", "preflight", "queries_info.json"),
                     "w"), indent=1)
print(json.dumps(info))
PY
  cp "$RUN/preflight_queries_val.json" "$RUN/out/preflight/queries_val.json"
}

stem_of() { arm_field "$1" 4; }

compare_body() {
  local args=() a ref
  rm -f "$RUN/out/preflight.json"   # never read a stale result of an earlier run
  for a in "${ARMS[@]}"; do
    ref="preflight_ref/$(stem_of "$a")_val.jsonl"
    awk -v p="$ref" '{ f = $2; sub(/^\*/, "", f) } f == p' weights.sha256 | grep -q . \
      || { echo "refusing: $ref is not listed in weights.sha256"; exit 1; }
    awk -v p="$ref" '{ f = $2; sub(/^\*/, "", f) } f == p' weights.sha256 \
      | (cd "$RUN/weights" && sha256sum --strict -c -) \
      || { echo "refusing: $ref missing or its sha256 differs"; exit 1; }
    args+=(--arm "$a=$RUN/out/preflight/${a}_val.jsonl,$RUN/weights/$ref")
  done
  "$PY" -I scripts/pipeline/preflight_compare.py --queries "$RUN/preflight_queries_val.json" \
    --index "$PF/derived/index_val.json" --out "$RUN/out/preflight.json" "${args[@]}"
}

# stage is called plainly (under || set -e would not apply inside the body)
set +e; stage preflight_data data_body; rc=$?; set -e
[ "$rc" = 0 ] || exit 1
fail=0
for a in "${ARMS[@]}"; do
  bash "$(dirname "$0")/42_test_infer.sh" "preflight:$a" || { echo "pre-flight inference $a failed"; fail=1; }
done
# the comparison runs even after a failed inference (a missing file fails that arm), so that
# run/out/preflight.json always records the outcome
set +e; stage preflight compare_body; rc=$?; set -e
[ "$rc" = 0 ] || fail=1
exit "$fail"
