"""Analysis rules: absent structures, expected rows, precondition L and outcome D, zero-area
answers, cross-validation completeness and gating, outputs of earlier code (British keys),
comparator seeds, leave-one-patient-out (brute force), the interpretability rule for
contrasts, validation-only checkpoints, the GIF tie and missing-box rules."""
import copy
import json
import os
import shutil
import sys

import numpy as np

from fth.contract import pred_row, write_jsonl
from fth.predio import read_predictions
from fth.prompts import parse_answer

from helpers import NO_LA, PIPE, REPO, analyze, fake_preds_for, nola, py, run

sys.path.insert(0, os.path.join(REPO, "scripts"))


def test_prep_skips_absent_structure(nola):
    rep = json.load(open(os.path.join(nola["out"], "prep_report.json")))["val"]
    key = "_".join(NO_LA)
    assert rep["absent_reference_structures"]["frame_structures"] == [f"{key}|la"]
    qs = json.load(open(os.path.join(nola["out"], "queries_val.json")))
    assert not [q for q in qs if q["qid"].startswith(key + "|la|")]
    assert len([q for q in qs if q["qid"].startswith(key + "|")]) == 3 + 2   # 3 clean + lv warps
    assert rep["queries"] == 16 * 8 - 3
    truth = json.load(open(os.path.join(nola["der"], "warp_truth_val.json")))
    assert f"{key}|la|110" not in truth and f"{key}|lv|110" in truth
    assert not os.path.exists(os.path.join(nola["out"], "img", f"{key}_warp_la_110.png"))
    import numpy as np
    keys = [str(k) for k in np.load(os.path.join(nola["out"], "seg_val.npz"))["key"]]
    assert f"{key}_warp_la_110" not in keys and f"{key}_warp_lv_110" in keys


def test_la_count_counts_the_absent_frame(nola):
    r = py(os.path.join(PIPE, "la_count.py"), "--index", os.path.join(nola["der"], "index_val.json"))
    assert r.returncode == 0 and "15 of 16 (A2C 8, A4C 7)" in r.stdout


def test_choose_main_recipe_with_absent_frame(nola, tmp_path):
    qs = [q for q in json.load(open(os.path.join(nola["out"], "queries_val.json")))
          if q["cond"] == "clean" and q["struct"] in ("lv", "la")]
    fake_preds_for(qs, str(tmp_path / "e3.jsonl"))
    fake_preds_for(qs, str(tmp_path / "e6.jsonl"))
    cmr = os.path.join(PIPE, "choose_main_recipe.py")
    idx = os.path.join(nola["der"], "index_val.json")
    r = py(cmr, "--ep3", str(tmp_path / "e3.jsonl"), "--ep6", str(tmp_path / "e6.jsonl"),
           "--index", idx, "--out", str(tmp_path / "mr.json"))
    assert r.returncode == 0, r.stderr                # the absent LA key is not expected
    assert json.load(open(tmp_path / "mr.json"))["inputs"]["n_frame_structures"] == 31
    # fix 3: a file missing an expected row is refused
    fake_preds_for(qs, str(tmp_path / "e6.jsonl"), drop=1)
    r = py(cmr, "--ep3", str(tmp_path / "e3.jsonl"), "--ep6", str(tmp_path / "e6.jsonl"),
           "--index", idx, "--out", str(tmp_path / "mr2.json"))
    assert r.returncode != 0 and "missing" in (r.stdout + r.stderr)
    assert not (tmp_path / "mr2.json").exists()


def test_analysis_expected_rows_and_missing_rows(nola, tmp_path):
    qs = json.load(open(os.path.join(nola["out"], "queries_val.json")))
    fake_preds_for(qs, str(tmp_path / "u.jsonl"))
    r = analyze(nola, tmp_path, {"unet": tmp_path / "u.jsonl"})
    assert r.returncode == 0, r.stderr
    m = json.load(open(tmp_path / "an" / "metrics.json"))
    assert m["localization"]["unet"]["la"]["n_frames"] == 15       # absent frame excluded
    assert m["localization"]["unet"]["la"]["n_missing"] == 0        # ... and not a missing row
    assert m["queries"]["unet"]["all"]["n_queries"] == len(qs)      # f: queries actually asked
    fake_preds_for(qs, str(tmp_path / "u2.jsonl"), drop=2)
    r = analyze(nola, tmp_path, {"unet": tmp_path / "u2.jsonl"})
    assert r.returncode != 0 and "lack expected rows" in r.stderr
    r = analyze(nola, tmp_path, {"unet": tmp_path / "u2.jsonl"}, ["--allow-missing-rows"])
    assert r.returncode == 0
    assert "WARNING: prediction rows missing" in open(tmp_path / "an" / "summary.md").read()


def test_precondition_L_and_outcome_D(nola, tmp_path):
    qs = json.load(open(os.path.join(nola["out"], "queries_val.json")))
    fake_preds_for(qs, str(tmp_path / "u.jsonl"))
    fake_preds_for(qs, str(tmp_path / "far.jsonl"), offset=0.6)   # far off: below the prior
    r = analyze(nola, tmp_path, {"unet": tmp_path / "u.jsonl", "vlm_a_ep6": tmp_path / "far.jsonl"})
    assert r.returncode == 0, r.stderr
    m = json.load(open(tmp_path / "an" / "metrics.json"))
    assert m["precondition_L"]["holds"] is False
    s = open(tmp_path / "an" / "summary.md").read()
    assert "Outcome D" in s and "P1: U-Net - VLM-A (main) (R_sys" not in s
    nc = open(tmp_path / "an" / "named_contrasts.csv").read()
    assert "does not hold" in nc and "reported only if L holds" in nc
    # gating (b): the share table is not interpretable for an arm below the prior
    assert m["share_of_prior_to_unet"].get("vlm_a_ep6", {}).get("lv", {}) == {"interpretable": False}


def test_zero_area_status():
    assert parse_answer('{"present": true, "bbox_2d": [5, 5, 5, 40]}')["status"] == "zero_area"
    assert parse_answer('{"present": false, "bbox_2d": [0, 0, 0, 0]}')["status"] == "declined"
    assert parse_answer("no idea")["status"] == "unparseable"
    from fth.predio import read_predictions, prediction_row, write_predictions
    import tempfile
    p = os.path.join(tempfile.mkdtemp(), "z.jsonl")
    write_predictions(p, [prediction_row("patient0001", "2CH", "ED", "lv", "clean", "zero_area",
                                         None)])
    assert list(read_predictions(p)[0].values())[0]["status"] == "zero_area"


def test_cv_completeness_and_gate():
    from fth.cvanalysis import completeness, incomplete
    idx = [{"pid": p, "view": v, "phase": ph, "box_px": {"lv": [0, 0, 1, 1],
                                                          "la": None if p == "b" else [0, 0, 1, 1]}}
           for p in ("a", "b") for v in ("2CH", "4CH") for ph in ("ED", "ES")]
    fold_of = {"a": 0, "b": 1}
    full = {(f"{p}_{v}_{ph}", s, "clean"): {"status": "box", "box": [0, 0, 1, 1]}
            for p in ("a", "b") for v in ("2CH", "4CH") for ph in ("ED", "ES")
            for s in ("lv", "la") if not (p == "b" and s == "la")}
    comp = completeness(idx, fold_of, {0: {}, 1: {}}, {"unet": full}, 2)
    assert comp["fold1"]["expected_rows"] == 4 and incomplete(comp, ["unet"]) == []
    part = dict(full)
    part.pop(("a_2CH_ED", "lv", "clean"))
    probs = incomplete(completeness(idx, fold_of, {0: {}}, {"unet": part}, 2), ["unet"])
    assert "fold0: unet lacks 1 of 8 expected rows" in probs and "fold1: prior missing" in probs


def test_expected_rows_come_from_the_design(nola, tmp_path):
    qs = json.load(open(os.path.join(nola["out"], "queries_val.json")))
    clean = [q for q in qs if q["cond"] == "clean"]
    fake_preds_for(qs, str(tmp_path / "u.jsonl"))
    fake_preds_for(clean, str(tmp_path / "v_clean.jsonl"))
    (tmp_path / "empty.jsonl").write_text("")
    base = {"unet": tmp_path / "u.jsonl"}
    r = analyze(nola, tmp_path, {**base, "vlm_a_ep6": tmp_path / "v_clean.jsonl"})
    assert r.returncode != 0 and "lack expected rows" in r.stderr and "warp" in r.stderr
    r = analyze(nola, tmp_path, {**base, "detector": tmp_path / "empty.jsonl"})
    assert r.returncode != 0 and "no rows" in r.stderr
    # the zero-shot arm may lack the warp rows (zero-shot rule) ...
    r = analyze(nola, tmp_path, {**base, "zeroshot": tmp_path / "v_clean.jsonl"})
    assert r.returncode == 0, r.stderr
    # ... but a chamber it was run on must be complete
    lv_part = [q for q in qs if q["cond"] == "clean" or q["struct"] == "lv"]
    fake_preds_for(lv_part, str(tmp_path / "zs_lv.jsonl"), drop=1)
    r = analyze(nola, tmp_path, {**base, "zeroshot": tmp_path / "zs_lv.jsonl"})
    assert r.returncode != 0 and "lack expected rows" in r.stderr


def british(obj):
    """Inverse of fth.compat for the test: keys as the earlier code wrote them."""
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            for a, b in (("uncentered", "uncentred"), ("centered", "centred"),
                         ("center", "centre")):
                k = k.replace(a, b)
            out[k] = british(v)
        return out
    if isinstance(obj, list):
        return [british(v) for v in obj]
    return obj


def test_gates_read_earlier_british_keys(tmp_path):
    from fth.compat import american_keys
    src = os.path.join(REPO, "results", "pilot_validation", "metrics.json")
    m = json.load(open(src))
    old = british(m)
    assert "centred" in json.dumps(old) and american_keys(old) == m
    (tmp_path / "old.json").write_text(json.dumps(old))
    args = ["--alias", "vlm_a=lora_3ep", "--alias", "detector=lora_1ep", "--main-recipe",
            str(tmp_path / "none.json"), "--w0", str(tmp_path / "none.json")]
    r_new = py(os.path.join(REPO, "scripts", "check_gates.py"), src, *args)
    r_old = py(os.path.join(REPO, "scripts", "check_gates.py"), str(tmp_path / "old.json"), *args)
    assert r_new.stdout == r_old.stdout and "R_sys centered" in r_new.stdout, r_old.stdout


def test_comparator_seed_rows(nola, tmp_path):
    qs = json.load(open(os.path.join(nola["out"], "queries_val.json")))
    fake_preds_for(qs, str(tmp_path / "u.jsonl"))
    fake_preds_for(qs, str(tmp_path / "v.jsonl"), offset=0.02)
    arms = {"unet": tmp_path / "u.jsonl", "vlm_a_ep6": tmp_path / "v.jsonl"}
    r = analyze(nola, tmp_path, arms)
    assert r.returncode == 0, r.stderr
    rows = (tmp_path / "an" / "named_contrasts.csv").read_text().splitlines()
    seed = [x for x in rows if ("seed 1 - VLM-A" in x or "seed 2 - VLM-A" in x or "mean of" in x)
            and not x.startswith("vision-tower")]
    assert len(seed) == 6 and all("not available" in x for x in seed), seed
    # with three identical U-Net files the mean-of-seeds contrast equals P1
    for k in (1, 2):
        shutil.copy(tmp_path / "u.jsonl", tmp_path / f"u{k}.jsonl")
        arms[f"unet_seed{k}"] = tmp_path / f"u{k}.jsonl"
    r = analyze(nola, tmp_path, arms)
    assert r.returncode == 0, r.stderr
    m = json.load(open(tmp_path / "an" / "metrics.json"))
    c = m["contrasts"]
    mean = c["mean(unet+unet_seed1+unet_seed2)-vlm_a_ep6"]["lv"]["r_sys_centered"]
    p1 = c["unet-vlm_a_ep6"]["lv"]["r_sys_centered"]
    assert mean.get("interpretable") == p1.get("interpretable")
    a, b = (mean, p1) if mean.get("interpretable", True) else (
        mean["raw_not_interpretable"], p1["raw_not_interpretable"])
    assert abs(a["est"] - b["est"]) < 1e-12 and max(abs(x - y) for x, y in zip(a["ci"], b["ci"])) < 1e-12
    rows = (tmp_path / "an" / "named_contrasts.csv").read_text()
    assert '"P1, mean of the three U-Net seeds - VLM-A (main)",mean(unet+unet_seed1+unet_seed2)' in rows
    assert ",la,r_sys_centered,named secondary (left atrium)," in rows
    assert ",la,mean_iou,named secondary (left atrium)," in rows


def noisy_preds(nola, path, seed, scale=0.02, offset=0.0):
    """Reference boxes plus per-frame noise (so that the arms differ in responsiveness)."""
    idx = {f"{r['pid']}_{r['view']}_{r['phase']}": r
           for r in json.load(open(os.path.join(nola["der"], "index_val.json")))}
    qs = json.load(open(os.path.join(nola["out"], "queries_val.json")))
    rng = np.random.default_rng(seed)
    rows = []
    for q in qs:
        r = idx[f"{q['pid']}_{q['view']}_{q['phase']}"]
        b = r["box_px"][q["struct"]]
        box = [b[0] / r["W"], b[1] / r["H"], b[2] / r["W"], b[3] / r["H"]]
        box = list(np.clip(np.array(box) + offset + rng.normal(0, scale, 4), 0, 1))
        box = [min(box[0], box[2] - 0.01), min(box[1], box[3] - 0.01), box[2], box[3]]
        rows.append(pred_row(q["pid"], q["view"], q["phase"], q["struct"], q["cond"], box))
    write_jsonl(rows, path)


def brute_centered_r(nola, path, drop=None):
    """Centered R_sys of the LV computed directly: per view and edge, the predicted and true
    ED->ES changes are centered by their mean over the remaining patient-views."""
    idx = {(r["pid"], r["view"], r["phase"]): r
           for r in json.load(open(os.path.join(nola["der"], "index_val.json")))}
    preds, _ = read_predictions(path)
    dp, dt = {}, {}
    for (pid, view, ph), r in idx.items():
        if ph != "ED" or pid == drop:
            continue
        es = idx[(pid, view, "ES")]
        t = [np.array(x["box_px"]["lv"], float) / [x["W"], x["H"], x["W"], x["H"]] for x in (r, es)]
        p = [np.array(preds[(f"{pid}_{view}_{q}", "lv", "clean")]["box"]) for q in ("ED", "ES")]
        dp.setdefault(view, []).append(p[1] - p[0])
        dt.setdefault(view, []).append(t[1] - t[0])
    num = den = 0.0
    for v in dp:
        P, T = np.array(dp[v]), np.array(dt[v])
        P, T = P - P.mean(0), T - T.mean(0)
        num += (P * T).sum()
        den += (T * T).sum()
    return num / den


def test_leave_one_patient_out_matches_brute_force(nola, tmp_path):
    for name, seed, sc in (("u", 1, 0.005), ("d", 2, 0.01), ("v", 3, 0.03)):
        noisy_preds(nola, str(tmp_path / f"{name}.jsonl"), seed, sc)
    r = analyze(nola, tmp_path, {"unet": tmp_path / "u.jsonl", "detector": tmp_path / "d.jsonl",
                                 "vlm_a_ep6": tmp_path / "v.jsonl"})
    assert r.returncode == 0, r.stderr
    m = json.load(open(tmp_path / "an" / "metrics.json"))
    lo = m["leave_one_patient_out"]
    full_p1 = m["contrasts"]["unet-vlm_a_ep6"]["lv"]["r_sys_centered"]["est"]
    assert abs(full_p1 - (brute_centered_r(nola, tmp_path / "u.jsonl")
                          - brute_centered_r(nola, tmp_path / "v.jsonl"))) < 1e-9
    for lab, arm in (("P1: U-Net - VLM-A (main)", "u"), ("P2: detector - VLM-A (main)", "d")):
        v = lo[lab]["values"]
        assert len(v) == 4
        for pid, val in v.items():
            bf = (brute_centered_r(nola, tmp_path / f"{arm}.jsonl", pid)
                  - brute_centered_r(nola, tmp_path / "v.jsonl", pid))
            assert abs(val - bf) < 1e-9, (lab, pid, val, bf)
        assert lo[lab]["min"] == min(v.values()) and lo[lab]["max"] == max(v.values())
        assert v[lo[lab]["min_without"]] == lo[lab]["min"]
    nc = open(tmp_path / "an" / "named_contrasts.csv").read()
    assert "P1 leaving out one patient: minimum (without" in nc
    assert "P2 leaving out one patient: maximum (without" in nc
    assert "leaving out one patient:" in open(tmp_path / "an" / "summary.md").read()


def test_contrast_gating(nola, tmp_path):
    """A contrast on a gated quantity is withheld if any arm fails the rule (named and other
    contrasts, the mean of seeds, leave-one-out); mean-IoU contrasts are always reported."""
    noisy_preds(nola, str(tmp_path / "u.jsonl"), 1, 0.005)
    noisy_preds(nola, str(tmp_path / "far.jsonl"), 2, 0.01, offset=0.6)   # below the prior
    r = analyze(nola, tmp_path, {"unet": tmp_path / "u.jsonl", "detector": tmp_path / "u.jsonl",
                                 "vlm_a_ep6": tmp_path / "far.jsonl"},
                ["--contrast", "unet-detector"])
    assert r.returncode == 0, r.stderr
    m = json.load(open(tmp_path / "an" / "metrics.json"))
    c = m["contrasts"]
    for k in ("unet-vlm_a_ep6", "detector-vlm_a_ep6"):
        for metric in ("r_sys_centered", "r_sys_uncentered", "r_warp_110"):
            assert c[k]["lv"][metric]["interpretable"] is False, (k, metric)
        assert "est" in c[k]["lv"]["mean_iou"]                       # mean IoU: always reported
    assert c["unet-detector"]["lv"]["r_sys_centered"]["interpretable"] is True
    assert c["vlm_a_ep6-prior"]["lv"]["mean_iou"]["est"] < 0          # L reported, not withheld
    assert all(v == {"contrast": v["contrast"], "interpretable": False}
               for v in m["leave_one_patient_out"].values())
    nc = open(tmp_path / "an" / "named_contrasts.csv").read()
    assert "P1 leaving out one patient,unet-vlm_a_ep6,lv,r_sys_centered" in nc
    assert ",not interpretable,," in nc


def test_cv_gating_uses_pooled_out_of_fold_iou():
    src = open(os.path.join(REPO, "src", "fth", "cvanalysis.py")).read()
    assert 'ok = M.interpretable(res["mean_iou"]["est"],' in src
    assert 'if m.startswith("r_sys"):' in src          # only responsiveness contrasts are gated


def test_epoch_checkpoints_are_validation_only():
    rows = [ln.rstrip("\n").split("\t") for ln in open(os.path.join(PIPE, "arms.tsv"))
            if ln.strip() and not ln.startswith("#")]
    test = {r[0]: r[5] for r in rows}
    for e in (1, 2, 4, 5):
        assert test[f"vlm_a_ep{e}"] == "no"
    assert test["vlm_a_ep3"] == test["vlm_a_ep6"] == "yes"


def test_gif_ties_and_missing_box():
    from fth import metrics as M
    assert M.per_view_ratio(np.zeros(4), np.array([0.1, 0.2, -0.1, 0.05])) == 0.0
    assert M.lower_median_index([0.5, 0.2, 0.5, 0.2]) == 3   # sorted 0.2(1) 0.2(3) 0.5(0) 0.5(2)
    assert M.lower_median_index([0.3, 0.3, 0.3]) == 1                # ties: list order
    assert M.lower_median_index([0.1, 0.4, 0.2, 0.3]) == 2



def test_vision_tower_rows_are_listed_when_absent(nola, tmp_path):
    qs = json.load(open(os.path.join(nola["out"], "queries_val.json")))
    fake_preds_for(qs, str(tmp_path / "u.jsonl"))
    fake_preds_for(qs, str(tmp_path / "v.jsonl"), offset=0.02)
    r = analyze(nola, tmp_path, {"unet": tmp_path / "u.jsonl", "vlm_a_ep6": tmp_path / "v.jsonl"})
    assert r.returncode == 0, r.stderr
    rows = open(tmp_path / "an" / "named_contrasts.csv").read().splitlines()
    for lab in ("vision-tower arm - VLM-A (main)", "U-Net - vision-tower arm (main)",
                "detector - vision-tower arm (main)", "vision-tower arm seed 1 - VLM-A (main)"):
        mine = [x for x in rows if x.startswith(lab + ",")]
        assert len(mine) == 2 and all(",not available,," in x for x in mine), (lab, mine)
        assert {x.split(",")[3] for x in mine} == {"r_sys_centered", "mean_iou"}



def test_vision_tower_seed_means_match_brute_force(nola, tmp_path):
    arms = {"unet": ("u", 1, 0.005), "vlm_a_ep6": ("a0", 2, 0.03), "vlm_a_seed1_ep6": ("a1", 3, 0.03),
            "vlm_a_vt_ep6": ("v0", 4, 0.02), "vlm_a_vt_seed1_ep6": ("v1", 5, 0.015)}
    for name, seed, sc in arms.values():
        noisy_preds(nola, str(tmp_path / f"{name}.jsonl"), seed, sc)
    r = analyze(nola, tmp_path, {a: tmp_path / f"{n}.jsonl" for a, (n, _, _) in arms.items()})
    assert r.returncode == 0, r.stderr
    m = json.load(open(tmp_path / "an" / "metrics.json"))
    R = {a: brute_centered_r(nola, tmp_path / f"{n}.jsonl") for a, (n, _, _) in arms.items()}
    named, c = m["named_contrasts"], m["contrasts"]
    two = c[named["vision-tower seeds mean - VLM-A seeds mean (main)"]]["lv"]["r_sys_centered"]
    um = c[named["U-Net - vision-tower seeds mean (main)"]]["lv"]["r_sys_centered"]
    assert abs(two["est"] - ((R["vlm_a_vt_ep6"] + R["vlm_a_vt_seed1_ep6"]) / 2
                             - (R["vlm_a_ep6"] + R["vlm_a_seed1_ep6"]) / 2)) < 1e-9
    assert abs(um["est"] - (R["unet"] - (R["vlm_a_vt_ep6"] + R["vlm_a_vt_seed1_ep6"]) / 2)) < 1e-9
    assert two["ci"][0] < two["est"] < two["ci"][1] and um["ci"][0] < um["est"] < um["ci"][1]
    rows = open(tmp_path / "an" / "named_contrasts.csv").read()
    assert "vision-tower seeds mean - VLM-A seeds mean (main),mean(vlm_a_vt_ep6+vlm_a_vt_seed1_ep6)" \
        "-mean(vlm_a_ep6+vlm_a_seed1_ep6),lv,r_sys_centered,named secondary (vision-tower seeds)" in rows
    # without the main recipe's second seed: listed, not available
    r = analyze(nola, tmp_path, {a: tmp_path / f"{n}.jsonl" for a, (n, _, _) in arms.items()
                                 if a != "vlm_a_seed1_ep6"})
    rows = open(tmp_path / "an" / "named_contrasts.csv").read().splitlines()
    mine = [x for x in rows if x.startswith("vision-tower seeds mean - VLM-A seeds mean (main),")]
    assert len(mine) == 1 and ",not available,," in mine[0]
