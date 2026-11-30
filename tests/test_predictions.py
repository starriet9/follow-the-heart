"""The published predictions (predictions/): checksums, fields and contents, and (opt-in: CAMUS present and
FTH_UNSEAL_TEST=1 set by the caller) a recomputation from a CAMUS download and these files alone that reproduces the
committed result files."""
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRED = os.path.join(REPO, "predictions")
FIELDS = {"qid", "pid", "view", "phase", "struct", "cond", "status", "box_norm", "raw"}


def _sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def _sums(p):
    return {ln.split(None, 1)[1].strip().lstrip("./"): ln.split()[0] for ln in open(p) if ln.strip()}


def test_every_file_matches_the_checksum_list():
    sums = _sums(os.path.join(PRED, "SHA256SUMS"))
    files = {os.path.relpath(p, PRED) for p in glob.glob(os.path.join(PRED, "**", "*"), recursive=True) if os.path.isfile(p)}
    assert files - {"SHA256SUMS"} == set(sums)
    for name, h in sums.items():
        assert _sha(os.path.join(PRED, name)) == h, name


def test_the_test_session_checksums_verify_the_published_predictions():
    sums = _sums(os.path.join(PRED, "test", "preds_test.sha256"))
    assert len(sums) == 25
    for name, h in sums.items():
        assert _sha(os.path.join(PRED, "test", name)) == h, name
    session = _sums(os.path.join(PRED, "test", "SHA256SUMS"))
    for p in glob.glob(os.path.join(PRED, "test", "preds", "*")):
        name = "preds/" + os.path.basename(p)
        assert session[name] == _sha(p), name


def test_the_session_records_are_those_of_the_session():
    """Every file under predictions/test is listed in the session's own SHA256SUMS with the same checksum, except
    the session's later end-of-inference record and the checksum list itself; of the listed files only the three
    of derived/ are absent."""
    test = os.path.join(PRED, "test")
    session = _sums(os.path.join(test, "SHA256SUMS"))
    have = {os.path.relpath(p, test) for p in glob.glob(os.path.join(test, "**", "*"), recursive=True) if os.path.isfile(p)}
    assert have - set(session) == {"SHA256SUMS", "INFERENCE_ENDED"}
    assert set(session) - have == {"derived/index_test.json", "derived/warp_truth_test.json", "derived/clips_meta_test.json"}
    for name in have & set(session):
        assert _sha(os.path.join(test, name)) == session[name], name
    assert len(have & set(session)) == 150
    log = open(os.path.join(test, "logs", "weights_verified.log")).read().splitlines()
    assert len(log) == 35 and all(x.endswith(": OK") for x in log)
    assert open(os.path.join(test, "weights.sha256")).read() == open(os.path.join(REPO, "weights.sha256")).read()


def test_test_run_adapters_are_listed_in_weights_sha256():
    """The adapters of the test run were checksummed before it (weights.sha256, freeze commit). The fold models of
    the post hoc vision-tower cross-validation were trained after it and are not listed there."""
    weights = open(os.path.join(REPO, "weights.sha256")).read()
    side = glob.glob(os.path.join(PRED, "test", "preds", "*.source.json"))
    assert len(side) == 16
    for p in side:
        a = json.load(open(p))["adapter_sha256"]
        assert a is None or a in weights, p


def test_rows_hold_only_the_documented_fields():
    files = glob.glob(os.path.join(PRED, "**", "*.jsonl"), recursive=True)
    assert len(files) == 25 + 30 + 4          # test, cross-validation, pre-flight (validation frames)
    n = 0
    for p in files:
        for ln in open(p):
            if ln.strip():
                r = json.loads(ln)
                assert set(r) <= FIELDS, (p, set(r) - FIELDS)
                n += 1
    assert n > 50000


def test_no_image_mask_or_private_detail():
    for p in glob.glob(os.path.join(PRED, "**", "*"), recursive=True):
        if not os.path.isfile(p):
            continue
        assert not p.endswith((".png", ".gif", ".jpg", ".nii", ".nii.gz", ".npz", ".npy", ".pt", ".safetensors")), p
        text = open(p, encoding="utf-8", errors="replace").read()
        private = "/" + "home/|/Users/|runpod|" + r"\bpod[_ ]?id\b|[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+\.[A-Za-z]{2,}"
        assert not re.search(private, text, re.I), p
        assert not os.path.relpath(p, PRED).startswith(os.path.join("test", "derived")), p   # rebuilt from CAMUS, not shipped


def _opt_in():
    if os.environ.get("FTH_UNSEAL_TEST") != "1":
        pytest.skip("reads the test split of CAMUS: run with FTH_UNSEAL_TEST=1 to include it")
    if not os.path.isfile(os.path.join(REPO, "data", "camus", "database_split", "subgroup_testing.txt")):
        pytest.skip("CAMUS is not downloaded on this machine")


def _same_json(a, b, ignore):
    """Equal except at the given top-level-meta keys."""
    a, b = json.load(open(a)), json.load(open(b))
    for k in ignore:
        a.get("meta", {}).pop(k, None)
        b.get("meta", {}).pop(k, None)
    return a == b


def test_a_recomputation_from_camus_and_these_files_reproduces_the_results(tmp_path):
    """Rebuilds the inputs from CAMUS into a temporary folder, runs the test analysis and both cross-validation
    analyses, and compares with the committed files: everything equal except the runtime of the test analysis and
    the input paths recorded by the vision-tower cross-validation."""
    _opt_in()
    py, out, der = sys.executable, tmp_path / "reproduce", tmp_path / "derived"
    run = lambda *c, **kw: subprocess.run(c, cwd=REPO, check=True, capture_output=True, text=True, **kw)  # noqa: E731
    r = run(py, "-I", "reproduce/rebuild_inputs.py", "--out", str(out), "--derived", str(der))
    assert "derived/index_test.json: identical" in r.stdout and "derived/warp_truth_test.json: identical" in r.stdout
    assert _sha(der / "index_trainval.json") == _sha(os.path.join(REPO, "data", "derived", "index_trainval.json")) \
        if os.path.isfile(os.path.join(REPO, "data", "derived", "index_trainval.json")) else True
    env = dict(os.environ, FTH_RUN_S2_ROOT=str(out))
    run("bash", "scripts/pipeline/50_analyze_test.sh", str(out / "test" / "out"), str(tmp_path / "test"), env=env)
    for f in os.listdir(os.path.join(REPO, "results", "test")):
        mine, ref = tmp_path / "test" / f, os.path.join(REPO, "results", "test", f)
        if f == "metrics.json":
            assert _same_json(mine, ref, ["runtime_s"]), f
        else:
            assert open(mine, "rb").read() == open(ref, "rb").read(), f
    run(py, "-I", "scripts/analyze_cv.py", "--preds", "predictions/cv/fold{k}/preds", "--folds", "predictions/cv/folds.json",
        "--prior", "predictions/cv/prior_fold{k}.json", "--index", str(der / "index_trainval.json"), "--out", str(tmp_path / "cv"))
    for f in ("metrics_cv.json", "per_fold.csv"):
        assert open(tmp_path / "cv" / f, "rb").read() == open(os.path.join(REPO, "results", "cv", f), "rb").read(), f
    run(py, "-I", "posthoc/vt_cv/analyze_vt_cv.py", "--index", str(der / "index_trainval.json"), "--out", str(tmp_path / "vt"))
    assert _same_json(tmp_path / "vt" / "metrics_vt_cv.json", os.path.join(REPO, "posthoc", "vt_cv", "results", "metrics_vt_cv.json"),
                      ["inputs", "vision_tower_folders"])
    for f in ("per_fold.csv", "wording.md"):
        assert open(tmp_path / "vt" / f, "rb").read() == open(os.path.join(REPO, "posthoc", "vt_cv", "results", f), "rb").read(), f
    shutil.rmtree(out, ignore_errors=True)
