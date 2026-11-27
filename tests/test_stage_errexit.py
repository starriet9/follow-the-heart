"""A failing command inside a stage body must fail the stage (G1: bash ignores set -e in a
function body called under if / || / && / !, even inside its subshell)."""
import os
import re
import shutil
import subprocess

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIPE = os.path.join(REPO, "scripts", "pipeline")

# every stage script with a body, with arguments that reach the body on an empty machine
CASES = ["00_setup.sh", "01_data.sh", "02_prep.sh", "03_smoke.sh", "04_model.sh",
         "05_coords.sh", "06_folds.sh", "10_zeroshot.sh val", "11_unet.sh 0", "12_detector.sh 0",
         "16_mergecheck.sh", "20_train_vlm.sh vlm_a_seed0", "39_preflight.sh", "40_test_data.sh",
         "41_test_prep.sh", "44_test_clips_prep.sh"]

FAIL_ONCE = """#!/bin/bash
printf x >> "{n}"
[ "$(wc -c < "{n}")" -le 1 ] && exit 7
exit 0
"""


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    base = tmp_path_factory.mktemp("errexit")
    repo = base / "repo"
    repo.mkdir()
    shutil.copytree(os.path.join(REPO, "scripts"), repo / "scripts")
    shutil.copytree(os.path.join(REPO, "configs"), repo / "configs")
    (repo / "results").mkdir()
    for f in ("prior_train.json", "main_recipe.json"):
        if os.path.isfile(os.path.join(REPO, "results", f)):
            shutil.copy(os.path.join(REPO, "results", f), repo / "results" / f)
    (repo / "PRESPEC.frozen").write_text("0" * 40 + "\n")
    (repo / "PRESPEC.md").write_text("Status: FROZEN\n")
    (repo / "upload").mkdir()
    for t in ("camus_val.tar", "camus_trainval.tar", "camus_test.tar"):   # extract fine (empty)
        subprocess.run(["tar", "-cf", str(repo / "upload" / t), "-T", "/dev/null"], check=True)
    return base


@pytest.mark.parametrize("case", CASES)
def test_first_failing_python_call_stops_the_stage(tree, case):
    repo, n = tree / "repo", tree / f"calls_{case.split()[0]}"
    shutil.rmtree(repo / "run", ignore_errors=True)
    shutil.rmtree(repo / "data", ignore_errors=True)
    if n.exists():
        n.unlink()
    py = tree / "failonce.sh"
    py.write_text(FAIL_ONCE.replace("{n}", str(n)))
    py.chmod(0o755)
    env = {k: v for k, v in os.environ.items() if not k.startswith("FTH_")}
    env.update(FTH_PY=str(py), FTH_SYS_PYTHON=str(py), FTH_LFCLI=str(py), FTH_UNSEAL_TEST="1",
               FTH_MODEL_PATH="/nonexistent", FTH_CAMUS_SOURCE="tarball")
    script, *args = case.split()
    r = subprocess.run(["bash", f"scripts/pipeline/{script}", *args], cwd=repo, env=env,
                       capture_output=True, text=True, timeout=120)
    assert r.returncode != 0, (case, r.stdout, r.stderr)
    markers = os.listdir(repo / "run" / "markers") if (repo / "run" / "markers").is_dir() else []
    assert not [m for m in markers if m.endswith(".done")], (case, markers)
    calls = n.read_text() if n.exists() else ""
    # the first python call failed: nothing after it in the body may have run
    assert len(calls) == 1, (case, len(calls), markers)


UNSAFE = [re.compile(r"\b(if|elif|while|until)\s+(!\s*)?stage\b"),     # if stage / if ! stage
          re.compile(r"(\|\||&&|!)\s*stage\b"),                         # ... || stage, ! stage
          re.compile(r"^\s*stage\b[^;]*(\|\||&&)")]                    # stage ... || / &&


def test_no_stage_call_in_a_conditional_context():
    hits = []
    for f in sorted(os.listdir(PIPE)):
        if not f.endswith(".sh") or f == "lib.sh":
            continue
        for i, ln in enumerate(open(os.path.join(PIPE, f)), 1):
            code = ln.split("#", 1)[0]
            if any(rx.search(code) for rx in UNSAFE):
                hits.append(f"{f}:{i}: {ln.strip()}")
    assert not hits, hits
    # the pattern finder itself
    assert any(rx.search("stage x body || exit 1") for rx in UNSAFE)
    assert any(rx.search("if ! stage x body; then") for rx in UNSAFE)
    assert not any(rx.search('stage "test_$arm" body;;') for rx in UNSAFE)


def test_stage_refuses_a_conditional_call(tmp_path):
    d = tmp_path / "scripts" / "pipeline"
    d.mkdir(parents=True)
    shutil.copy(os.path.join(PIPE, "lib.sh"), d / "lib.sh")
    (d / "x.sh").write_text("""set -euo pipefail
source "$(dirname "$0")/lib.sh"
b() { false; echo "MUST NOT PRINT"; true; }
set +e; stage plain b; rc=$?; set -e
echo "plain rc=$rc"
stage cond b || echo "conditional rc=$?"
""")
    r = subprocess.run(["bash", str(d / "x.sh")], capture_output=True, text=True)
    assert "plain rc=1" in r.stdout and "conditional rc=2" in r.stdout, r.stdout + r.stderr
    assert "refusing" in r.stderr
    assert "MUST NOT PRINT" not in (tmp_path / "run" / "logs" / "plain.log").read_text()
    assert sorted(os.listdir(tmp_path / "run" / "markers")) == ["plain.failed"]
