"""analyze_vt_cv.py on synthetic folds with a planted slope: it recovers the planted contrast, refuses
an incomplete set of folds, checks equality with the pre-specified cross-validation, and words the
result as PLAN.md says. On the real outputs (when present on this machine) the equality with
results/cv/metrics_cv.json is checked."""
import glob
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

import analyze_vt_cv as A
from vtcv_posthoc_helpers import REPO
from fth.contract import pred_row

VIEWS, PHASES = ("2CH", "4CH"), ("ED", "ES")
N_PER_FOLD = 8
SLOPE = {"vlm_ep3": 0.4, "vlm_ep6": 0.5, "vlm_vt_ep3": 0.7, "vlm_vt_ep6": 0.8,
         "detector": 0.6, "unet": 0.9}


def synthetic(root, seed=0):
    """Index, folds, priors and prediction folders: predicted ED->ES change = mean change +
    SLOPE x patient-specific change (+ small noise), so centered R_sys ~ SLOPE."""
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)
    pids = [f"patient{i:04d}" for i in range(1, 5 * N_PER_FOLD + 1)]
    fold_of = {p: i % 5 for i, p in enumerate(pids)}
    W, H = 500, 600
    index, truth = [], {}
    mean_dt = {"lv": np.array([0.02, 0.04, -0.02, -0.05]), "la": np.array([0.0, 0.01, 0.0, -0.01])}
    base = {"lv": np.array([0.35, 0.15, 0.65, 0.60]), "la": np.array([0.40, 0.62, 0.68, 0.92])}
    for p in pids:
        for v in VIEWS:
            for s in ("lv", "la"):
                b0 = base[s] + rng.normal(0, 0.02, 4)
                spec = rng.normal(0, 0.015, 4)
                truth[(p, v, s)] = (b0, b0 + mean_dt[s] + spec, spec)
            for ph in PHASES:
                i = 0 if ph == "ED" else 1
                index.append({"split": "train", "pid": p, "view": v, "phase": ph, "W": W, "H": H,
                              "box_px": {s: list(truth[(p, v, s)][i] * [W, H, W, H])
                                         for s in ("lv", "la")}})
    json.dump(index, open(root / "index.json", "w"))
    json.dump({"n_folds": 5, "fold_of": fold_of}, open(root / "folds.json", "w"))
    for k in range(5):
        json.dump({"prior_normalized_boxes_train": {f"{v}/{s}": list(base[s]) for v in VIEWS
                                                    for s in ("lv", "la")}},
                  open(root / f"prior_fold{k}.json", "w"))
    for arm, sl in SLOPE.items():
        sub = "vt" if "vt" in arm else "main"
        for k in range(5):
            d = root / sub / f"fold{k}"
            d.mkdir(parents=True, exist_ok=True)
            rows = []
            for p in [q for q in pids if fold_of[q] == k]:
                for v in VIEWS:
                    for s in ("lv", "la"):
                        b0, _, spec = truth[(p, v, s)]
                        e = rng.normal(0, 0.003, 4)
                        p0 = b0 + e
                        p1 = p0 + mean_dt[s] + sl * spec + rng.normal(0, 0.001, 4)
                        rows += [pred_row(p, v, "ED", s, "clean", list(p0)),
                                 pred_row(p, v, "ES", s, "clean", list(p1))]
            with open(d / f"{arm}.jsonl", "w") as f:
                f.write("".join(json.dumps(r) + "\n" for r in rows))
    (root / "main_recipe.json").write_text('{"main_epochs": 6}\n')
    return root


def args(root, out, ref, extra=()):
    return ["--preds", str(root / "main" / "fold{k}"), "--vt-preds", str(root / "vt" / "fold{k}"),
            "--index", str(root / "index.json"), "--folds", str(root / "folds.json"),
            "--prior", str(root / "prior_fold{k}.json"), "--main-recipe",
            str(root / "main_recipe.json"), "--reference", str(ref), "--resamples", "300",
            "--out", str(out), *extra]


def reference(root):
    """The pre-specified analysis (scripts/analyze_cv.py, unchanged) on the main-recipe files."""
    out = root / "cv"
    r = subprocess.run([sys.executable, "-I", os.path.join(REPO, "scripts", "analyze_cv.py"),
                        "--preds", str(root / "main" / "fold{k}"), "--index", str(root / "index.json"),
                        "--folds", str(root / "folds.json"), "--prior", str(root / "prior_fold{k}.json"),
                        "--main-recipe", str(root / "main_recipe.json"), "--resamples", "300",
                        "--out", str(out)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    return out / "metrics_cv.json"


@pytest.fixture(scope="module")
def syn(tmp_path_factory):
    root = synthetic(tmp_path_factory.mktemp("syn") / "d")
    return root, reference(root)


def test_recovers_the_planted_contrast(syn, tmp_path):
    root, ref = syn
    out = tmp_path / "out"
    A.main(args(root, out, ref))
    m = json.load(open(out / "metrics_vt_cv.json"))
    c = m["contrasts"][A.INTEREST]["lv"]
    assert c["r_sys_centered"]["est"] == pytest.approx(0.3, abs=0.03)
    assert c["r_sys_centered"]["ci"][0] > 0
    assert m["contrasts"]["U-Net - vision-tower, ep6: unet - vlm_vt_ep6"]["lv"]["r_sys_centered"][
        "est"] == pytest.approx(0.1, abs=0.03)
    assert m["contrasts"]["vision-tower - main recipe, ep3: vlm_vt_ep3 - vlm_ep3"]["la"][
        "r_sys_centered"]["est"] == pytest.approx(0.3, abs=0.06)
    assert m["meta"]["post_hoc"] is True and m["meta"]["n_patients"] == 5 * N_PER_FOLD
    assert set(m["meta"]["gpu_of_vision_tower_folds"]) == {f"fold{k}" for k in range(5)}
    w = open(out / "wording.md").read()
    g = c["r_sys_centered"]
    assert A.SENTENCE.format(d=A.num(g["est"]), lo=A.num(g["ci"][0]), hi=A.num(g["ci"][1])) in w
    assert A.DIRECTION["above"] in w and A.LIMITS in w
    rows = open(out / "per_fold.csv").read().splitlines()
    assert rows[0] == "fold,arm,struct,mean_iou,mean_iou_minus_prior,r_sys_uncentered,r_sys_centered"
    assert sum(r.startswith("fold2,vlm_vt_ep6 - vlm_ep6,lv,") for r in rows) == 1


def test_relaunched_fold_uses_the_complete_folder(syn, tmp_path):
    """Fold 2 was relaunched: the first pod's folder holds a cut-off vlm_vt_ep3 and no ep6, the
    second pod's folder is complete. The complete one is used; the other is listed as ignored;
    the numbers equal those of the run without the extra folder; no absolute path is written."""
    root, ref = syn
    work = tmp_path / "d"
    shutil.copytree(root, work)
    vt = work / "vt"
    for k in range(5):                                  # one folder per pod: vt/<label>/fold<k>
        (vt / "pods" / f"p{k}").mkdir(parents=True)
        shutil.move(str(vt / f"fold{k}"), str(vt / "pods" / f"p{k}" / f"fold{k}"))
    old = vt / "pods" / "p2_first" / "fold2"
    old.mkdir(parents=True)
    lines = (vt / "pods" / "p2" / "fold2" / "vlm_vt_ep3.jsonl").read_text().splitlines(keepends=True)
    (old / "vlm_vt_ep3.jsonl").write_text("".join(lines[:10]))
    a = args(work, tmp_path / "out", ref)
    a[a.index("--vt-preds") + 1] = str(vt / "pods" / "*" / "fold{k}")
    A.main(a)
    m = json.load(open(tmp_path / "out" / "metrics_vt_cv.json"))
    ch = m["meta"]["vision_tower_folders"]["fold2"]
    assert ch["used"].endswith("pods/p2/fold2")
    assert ch["ignored"] == [{"folder": ch["ignored"][0]["folder"], "reason": "vlm_vt_ep6 absent"}]
    assert ch["ignored"][0]["folder"].endswith("pods/p2_first/fold2")
    text = open(tmp_path / "out" / "metrics_vt_cv.json").read()
    assert str(tmp_path) not in text and '"/' not in text            # no absolute path
    ref_run = tmp_path / "out_ref"
    A.main(args(root, ref_run, ref))
    r0 = json.load(open(ref_run / "metrics_vt_cv.json"))
    assert m["contrasts"] == r0["contrasts"] and m["per_fold"] == r0["per_fold"]
    # a second complete candidate is refused; a cut-off ep6 next to a complete ep3 is ignored
    shutil.copytree(vt / "pods" / "p2" / "fold2", vt / "pods" / "p2_dup" / "fold2")
    with pytest.raises(SystemExit) as e:
        A.main(a)
    assert "fold2: two or more complete vision-tower folders" in str(e.value)
    shutil.rmtree(vt / "pods" / "p2_dup")
    (old / "vlm_vt_ep6.jsonl").write_text("".join(lines[:3]))
    A.main(a)
    m = json.load(open(tmp_path / "out" / "metrics_vt_cv.json"))
    assert m["meta"]["vision_tower_folders"]["fold2"]["ignored"][0]["reason"].startswith(
        "vlm_vt_ep3 lacks")


def test_refuses_unless_all_five_folds_are_complete(syn, tmp_path):
    root, ref = syn
    work = tmp_path / "d"
    shutil.copytree(root, work)
    f = work / "vt" / "fold2" / "vlm_vt_ep6.jsonl"
    lines = f.read_text().splitlines(keepends=True)
    f.write_text("".join(lines[:-1]))                                  # one row missing
    out = tmp_path / "out"
    with pytest.raises(SystemExit) as e:
        A.main(args(work, out, ref))
    assert "not completed" in str(e.value) and "fold2/vlm_vt_ep3" in str(e.value)
    assert "vlm_vt_ep6 lacks 1 of" in str(e.value)                     # why fold 2 was ignored
    (work / "vt" / "fold4" / "vlm_vt_ep3.jsonl").unlink()              # a file missing
    with pytest.raises(SystemExit) as e:
        A.main(args(work, out, ref))
    assert "fold4/vlm_vt_ep3" in str(e.value)
    assert not out.exists()                                            # nothing written


def test_equality_with_the_prespecified_analysis_is_enforced(syn, tmp_path):
    root, ref = syn
    bad = json.load(open(ref))
    node = bad["contrasts"]["P1 (main, ep6): unet - vlm_ep6"]["lv"]["r_sys_centered"]
    node["est"] = node["est"] + 1e-12                                  # the smallest change
    bref = tmp_path / "ref.json"
    json.dump(bad, open(bref, "w"))
    with pytest.raises(SystemExit) as e:
        A.main(args(root, tmp_path / "out", bref))
    assert "EQUALITY CHECK FAILED" in str(e.value)
    assert "contrasts/P1 (main, ep6): unet - vlm_ep6/lv/r_sys_centered/est" in str(e.value)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("ci,est,which", [((0.0, 0.2), 0.1, "includes"), ((0.001, 0.2), 0.1, "above"),
                                          ((-0.2, -0.0004), -0.1234, "below"),
                                          ((-0.2, 0.0), -0.1, "includes")])
def test_direction_sentence_on_unrounded_ends(ci, est, which):
    node = {"interpretable": True, "est": est, "ci": list(ci)}
    res = {"contrasts": {n: {"lv": {"r_sys_centered": node}, "la": {}} for n in A.vt_contrasts()},
           "per_fold": {}}
    w = A.wording(res)
    assert A.DIRECTION[which] in w
    assert f"is {A.num(est)} (95% interval [{A.num(ci[0])}, {A.num(ci[1])}];" in w
    if ci == (-0.2, -0.0004):
        assert "[-0.200, 0.000]" in w and A.DIRECTION["below"] in w   # rounds to 0, still below


def test_not_interpretable_contrast_writes_no_sentence():
    node = {"interpretable": False, "raw_not_interpretable": {"est": 0.1, "ci": [0.0, 0.2]}}
    res = {"contrasts": {n: {"lv": {"r_sys_centered": node}, "la": {}} for n in A.vt_contrasts()},
           "per_fold": {}}
    w = A.wording(res)
    assert "not interpretable" in w and not any(t in w for t in A.DIRECTION.values())


def test_equality_with_results_cv_on_this_machine(tmp_path):
    """With the published main-recipe fold files (predictions/cv) and stand-in vision-tower files (copies of the
    main recipe's), the main-recipe numbers equal results/cv/metrics_cv.json exactly. Needs the training frame
    index rebuilt from CAMUS (reproduce/rebuild_inputs.py)."""
    pre = os.path.join(REPO, "predictions", "cv", "fold{k}", "preds")
    need = [os.path.join(REPO, "data", "derived", "index_trainval.json"), os.path.join(REPO, "predictions", "cv", "folds.json")]
    if not all(os.path.isfile(p) for p in need) or not all(
            len(glob.glob(os.path.join(pre.format(k=k), "vlm_ep6.jsonl"))) == 1 for k in range(5)):
        pytest.skip("the training frame index (data/derived/index_trainval.json) is not on this machine")
    vt = tmp_path / "vt"
    for k in range(5):
        (vt / f"fold{k}").mkdir(parents=True)
        for e in (3, 6):
            shutil.copy(glob.glob(os.path.join(pre.format(k=k), f"vlm_ep{e}.jsonl"))[0],
                        vt / f"fold{k}" / f"vlm_vt_ep{e}.jsonl")
    cwd = os.getcwd()
    try:
        os.chdir(REPO)
        A.main(["--preds", pre, "--vt-preds", str(vt / "fold{k}"), "--out", str(tmp_path / "out")])
    finally:
        os.chdir(cwd)
    m = json.load(open(tmp_path / "out" / "metrics_vt_cv.json"))
    assert m["meta"]["equality_with_reference"].startswith("exact")
    assert m["contrasts"][A.INTEREST]["lv"]["r_sys_centered"]["est"] == 0.0
