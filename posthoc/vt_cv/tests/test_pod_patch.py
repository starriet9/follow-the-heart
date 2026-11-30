"""pod.patch: applies to the freeze commit; the runs vlm_a_vt_fold<k> are vlm_a_fold<k> with LoRA on
the vision tower (= vlm_a_vt on the fold data); the item vtfold:K trains and infers only the VLM,
after the fold-file check, with prediction files that cannot be confused with the main recipe's."""
import importlib.util
import os
import re
import subprocess
import sys

import pytest
import yaml

from vtcv_posthoc_helpers import FREEZE, PATCH, REPO, apply_patch, freeze_tree, have_freeze_commit

NAME_KEYS = ("output_dir", "adapter_name_or_path")


def cfg(tree, name):
    return yaml.safe_load(open(os.path.join(tree, "configs", "lf", f"{name}.yaml")))


def differing(a, b):
    return {k for k in set(a) | set(b) if a.get(k) != b.get(k)}


def lf_runs(tree):
    spec = importlib.util.spec_from_file_location(
        "lf_runs_patched", os.path.join(tree, "scripts", "pipeline", "lf_runs.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_patch_applies_to_a_clean_archive_of_the_freeze_commit(tmp_path):
    if not have_freeze_commit():
        pytest.skip(f"the freeze commit {FREEZE[:7]} is not available (no git history)")
    t = str(tmp_path / "clean")
    assert freeze_tree(t) == "git archive"
    r = apply_patch(t, check_only=True)
    assert r.returncode == 0, r.stderr
    # the patch adds files and changes only the run table, the session-1 item and a comment
    touched = re.findall(r"^diff --git a/(\S+) b/", open(PATCH).read(), re.M)
    changed = {p for p in touched if os.path.isfile(os.path.join(t, p))}
    assert changed == {"scripts/pipeline/lf_runs.py", "scripts/pipeline/run_session1.sh",
                       "scripts/pipeline/21_infer_vlm.sh"}, changed
    added = set(touched) - changed
    assert added == {f"configs/lf/vlm_a_vt_fold{k}{s}.yaml" for k in range(5) for s in ("", "_s2")} | {
        "scripts/pipeline/07_fold_check.sh", "scripts/pipeline/expected_fold_files.sha256",
        "scripts/pipeline/expected_fold_lf.sha256"}, added


def test_configs_differ_only_where_they_should(patched):
    for k in range(5):
        for s in ("", "_s2"):
            vt, main, vt_full = (cfg(patched, f"vlm_a_vt_fold{k}{s}"),
                                 cfg(patched, f"vlm_a_fold{k}{s}"), cfg(patched, f"vlm_a_vt{s}"))
            assert differing(vt, main) <= {"freeze_vision_tower", *NAME_KEYS}, (k, s)
            assert vt["freeze_vision_tower"] is False and main["freeze_vision_tower"] is True
            assert differing(vt, vt_full) <= {"dataset", "max_steps", "save_steps", *NAME_KEYS}
            assert (vt["dataset"], vt["max_steps"], vt["save_steps"]) == (f"camus_A_fold{k}", 960, 320)
            assert vt["output_dir"] == f"run/vlm/vlm_a_vt_fold{k}{s}"
            if s:
                assert vt["adapter_name_or_path"] == f"run/vlm/vlm_a_vt_fold{k}/checkpoint-960"
            # and the raw text: only the description line and those keys differ
            a = open(os.path.join(patched, "configs", "lf", f"vlm_a_vt_fold{k}{s}.yaml")).read()
            b = open(os.path.join(patched, "configs", "lf", f"vlm_a_fold{k}{s}.yaml")).read()
            diff = [x for x, y in zip(a.splitlines(), b.splitlines()) if x != y]
            assert len(a.splitlines()) == len(b.splitlines())
            assert all(re.match(r"(# LLaMA-Factory|freeze_vision_tower|output_dir|adapter_name_or_path)", x)
                       for x in diff), diff


def test_existing_configs_and_runs_are_unchanged(patched, tmp_path):
    base = str(tmp_path / "base")
    freeze_tree(base)
    for f in os.listdir(os.path.join(base, "configs", "lf")):
        assert open(os.path.join(base, "configs", "lf", f)).read() == \
            open(os.path.join(patched, "configs", "lf", f)).read(), f
    old, new = lf_runs(base), lf_runs(patched)
    for run in old.RUNS:
        assert old.RUNS[run] == new.RUNS[run]
        for e in range(1, 7):
            assert old.arm_name(run, e) == new.arm_name(run, e)
            assert old.checkpoint_dir(run, e) == new.checkpoint_dir(run, e)
        assert old.fold_of_run(run) == new.fold_of_run(run)
    for k in range(5):
        run = f"vlm_a_vt_fold{k}"
        assert new.fold_of_run(run) == k
        assert [new.arm_name(run, e) for e in (3, 6)] == ["vlm_vt_ep3", "vlm_vt_ep6"]
        assert new.checkpoint_dir(run, 6) == f"vlm_a_vt_fold{k}_s2/checkpoint-960"
    r = subprocess.run([sys.executable, "-I", "scripts/pipeline/make_lf_configs.py", "--check"],
                       cwd=patched, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    r = subprocess.run([sys.executable, "-I", "scripts/pipeline/check_lf_config.py"]
                       + [os.path.join("configs", "lf", f) for f in sorted(os.listdir(
                           os.path.join(patched, "configs", "lf")))],
                       cwd=patched, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_vtfold_item_plan(patched):
    env = {k: v for k, v in os.environ.items() if not k.startswith("FTH_")}
    env.update(DRY_RUN="1", GPU_MEM_GB="48", S_PER_STEP="6.6", VT_FACTOR="1")
    r = subprocess.run(["bash", "scripts/pipeline/run_session1.sh", "--deadline", "4102444800",
                        "--items", "vtfold:1,vtfold:3"], cwd=patched, capture_output=True,
                       text=True, env=env)
    assert r.returncode == 0, r.stdout + r.stderr
    names = [ln.split()[1] for ln in r.stdout.splitlines() if ln.strip().startswith("T+")]
    after = names[names.index("folds"):]
    # (a dry run lists folds and fold_files for every item; on the pod the second time is
    # skipped by their done markers)
    assert after == ["folds", "fold_files",
                     "vlm_vlm_a_vt_fold1", "infer_vlm_a_vt_fold1_ep3",
                     "vlm_vlm_a_vt_fold1_s2", "infer_vlm_a_vt_fold1_ep6",
                     "folds", "fold_files",
                     "vlm_vlm_a_vt_fold3", "infer_vlm_a_vt_fold3_ep3",
                     "vlm_vlm_a_vt_fold3_s2", "infer_vlm_a_vt_fold3_ep6"], after
    # no detector or U-Net, nothing in the background even on a 48 GB card
    assert not any("det" in n or "unet" in n for n in names)
    assert "[background]" not in "\n".join(ln for ln in r.stdout.splitlines() if "model" not in ln)
    # stage time: 960 steps x 6.6 s + 600 s
    assert re.search(r"vlm_vlm_a_vt_fold1\s+1:55", r.stdout)
    # a fold that does not fit is not started (8 h pod: the second fold of two)
    r = subprocess.run(["bash", "scripts/pipeline/run_session1.sh", "--deadline",
                        str(int(__import__("time").time()) + 27600), "--items",
                        "vtfold:0,vtfold:1"], cwd=patched, capture_output=True, text=True, env=env)
    assert "STOP  before vlm_a_vt_fold1" in r.stdout and "vlm_vlm_a_vt_fold1 " not in r.stdout
    src = open(os.path.join(patched, "scripts", "pipeline", "run_session1.sh")).read()
    assert 'EST_vtfstage=$(fsec "960 * $m + 600")' in src          # measured speed after stage 1
    assert "gpu_vt.txt" in src
    # stage 2 starts only if it and the epoch-6 inference fit; the epoch-6 inference then always
    # runs; a failed epoch-3 inference is retried once
    body = src[src.index("vt_fold() {"):src.index("run_always() {")]
    assert "if ! fits $((EST_vtfstage + EST_finfer)); then" in body
    assert body.index("fits $((EST_vtfstage + EST_finfer))") < body.index('"vlm_${run}_s2"')
    assert 'run_always "infer_${run}_ep6"' in body and "infer_${run}_ep3_retry" in body
    r = subprocess.run(["bash", "scripts/pipeline/run_session1.sh", "--items", "vtfold:5"],
                       cwd=patched, capture_output=True, text=True, env=env)
    assert r.returncode == 2 and "unknown item vtfold:5" in r.stderr


def test_prediction_file_names(patched):
    src = open(os.path.join(patched, "scripts", "pipeline", "21_infer_vlm.sh")).read()
    assert 'out="$RUN/out/folds/fold$fold/preds/$arm.jsonl"' in src
    new = lf_runs(patched)
    names = {new.arm_name(f"vlm_a_vt_fold{k}", e) for k in range(5) for e in range(1, 7)}
    main = {new.arm_name(f"vlm_a_fold{k}", e) for k in range(5) for e in range(1, 7)}
    assert names.isdisjoint(main) and names == {f"vlm_vt_ep{e}" for e in range(1, 7)}


def test_fold_file_check(patched):
    exp = open(os.path.join(patched, "scripts", "pipeline", "expected_fold_files.sha256")).read()
    paths = [ln.split()[1] for ln in exp.splitlines()]
    assert paths == (["data/derived/folds.json"]
                     + [f"data/derived/prior_fold{k}.json" for k in range(5)]
                     + [f"data/prep/folds/queries_fold{k}.json" for k in range(5)])
    stage = open(os.path.join(patched, "scripts", "pipeline", "07_fold_check.sh")).read()
    assert "sha256sum --strict -c scripts/pipeline/expected_fold_files.sha256" in stage
    assert "expected_fold_lf.sha256" in stage and "lf_normalized" in stage and "normalised" in stage
    lf = open(os.path.join(patched, "scripts", "pipeline", "expected_fold_lf.sha256")).read().split()
    assert lf[1::2] == [f"data/prep/lf/camus_A_fold{k}.json" for k in range(5)]
    # the pinned training sets on this machine (root-normalized as on the pod)
    if os.path.isfile(os.path.join(REPO, "data", "prep", "lf", "camus_A_fold0.json")):
        r = subprocess.run(["bash", "-c", 'PY="$1"; source /dev/null; cd "$2" && "$PY" -I -c "$3"',
                            "_", sys.executable, REPO, open(os.path.join(patched, "scripts", "pipeline",
                            "07_fold_check.sh")).read().split("\"$PY\" -I -c '")[1].split("'\n")[0]
                            .replace("scripts/pipeline/expected_fold_lf.sha256",
                                     os.path.join(patched, "scripts", "pipeline", "expected_fold_lf.sha256"))
                            .replace('"scripts/pipeline/hash_prep.py"',
                                     repr(os.path.join(patched, "scripts", "pipeline", "hash_prep.py")))],
                           capture_output=True, text=True)
        assert r.returncode == 0 and r.stdout.count(": OK") == 5, r.stdout + r.stderr
    assert os.access(os.path.join(patched, "scripts", "pipeline", "07_fold_check.sh"), os.X_OK)
    # where this machine holds the fold files of the pre-specified folds, they match
    have = [p for p in paths if os.path.isfile(os.path.join(REPO, p))]
    if not have:
        pytest.skip("no local fold files")
    r = subprocess.run(["sha256sum", "--strict", "-c", "-"], input="".join(
        ln + "\n" for ln in exp.splitlines() if ln.split()[1] in have), cwd=REPO,
        capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
