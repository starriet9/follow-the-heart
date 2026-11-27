"""scripts/fill_wording.py: every template occurs verbatim in PRESPEC.md section 5, and every rule
branch is taken on synthetic metrics (conventions, boundary rule, "not run", "not interpretable",
cross-validation readings, outcome D)."""
import copy
import json
import os
import subprocess
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
import fill_wording as F  # noqa: E402


def g(est, lo, hi):
    return {"est": est, "ci": [lo, hi], "interpretable": True}


ABOVE, INCL, BELOW = g(0.2, 0.1, 0.3), g(0.05, -0.05, 0.15), g(-0.2, -0.3, -0.1)
A = "vlm_a_ep6"


def base(p1=ABOVE, p2=INCL, holds=True, L=g(0.25, 0.22, 0.28), det_iou=g(0.07, 0.06, 0.09),
         seeds=("detector_seed1", "detector_seed2", "unet_seed1", "unet_seed2")):
    arms = {"prior": 0.56, A: 0.81, "vlm_a_ep3": 0.80, "unet": 0.89, "detector": 0.885}
    for s in seeds:
        arms[s] = 0.88
    loc = {x: {"lv": {"mean_iou": g(v, v - .01, v + .01)}} for x, v in arms.items()}
    resp = {x: {"lv": {"interpretable": True, "centered": g(v, v - .1, v + .1),
                       "uncentered": g(v + .2, v, v + .3)}}
            for x, v in ((A, 0.54), ("vlm_a_ep3", 0.5), ("unet", 0.77), ("detector", 0.68))}
    c = {f"unet-{A}": {"lv": {"r_sys_centered": p1, "mean_iou": g(0.08, 0.07, 0.09)},
                       "la": {"r_sys_centered": g(-0.006, -0.156, 0.16),
                              "mean_iou": g(0.133, 0.113, 0.155)}},
         f"detector-{A}": {"lv": {"r_sys_centered": p2, "mean_iou": det_iou},
                           "la": {"r_sys_centered": g(-0.084, -0.248, 0.082),
                                  "mean_iou": g(0.126, 0.106, 0.148)}},
         "vlm_a_ep6-vlm_a_ep3": {"lv": {"r_sys_centered": INCL}}}
    for s, v in zip(("detector_seed1", "detector_seed2", "unet_seed1", "unet_seed2"),
                    (0.10, 0.23, 0.28, 0.27)):
        if s in seeds:
            c[f"{s}-{A}"] = {"lv": {"r_sys_centered": g(v, v - .1, v + .1)}}
    named = {"P2, mean of the three detector seeds - VLM-A (main)": f"mean(d)-{A}",
             "P1, mean of the three U-Net seeds - VLM-A (main)": f"mean(u)-{A}"}
    c[f"mean(d)-{A}"] = {"lv": {"r_sys_centered": g(0.155, 0.02, 0.27)}}
    c[f"mean(u)-{A}"] = {"lv": {"r_sys_centered": g(0.26, 0.14, 0.38)}}
    return {"meta": {"split": "test", "main_epochs": 6}, "named_contrasts": named,
            "contrasts": c, "responsiveness": resp, "localization": loc,
            "contraction": {A: {"interpretable": True,
                                "area_change_ratio_of_means": g(0.8, 0.7, 0.9)},
                            "unet": {"interpretable": True,
                                     "area_change_ratio_of_means": g(0.98, 0.9, 1.05)}},
            "leave_one_patient_out": {
                "P1: U-Net - VLM-A (main)": {"interpretable": True, "min": 0.187, "max": 0.247},
                "P2: detector - VLM-A (main)": {"interpretable": True, "min": 0.113,
                                                "max": 0.209}},
            "precondition_L": {"arm": A, "holds": holds, "lv_mean_iou_minus_prior": L}}


def test_templates_are_verbatim_in_prespec():
    text = open(os.path.join(REPO, "PRESPEC.md")).read()
    sec5 = text[text.index("## 5."):text.index("## 6.")]
    missing = [t for t in F.TEMPLATES if t not in sec5]
    assert not missing, missing
    # every quoted sentence of section 5 is a template of the filler. Quotes pair within each
    # line; a short quotation (opening quote before a lowercase word, at most 20 characters) is
    # masked first, so that one inside a template (the headline's "the VLM") does not split it
    # into fragments; short quoted words outside templates are under 30 characters either way
    import re
    inner = re.compile(r'"([a-z][^"]{0,19})"')
    mask = lambda s: inner.sub("\u2039\\1\u203a", s)    # noqa: E731
    quoted = [q for ln in sec5.splitlines() for q in re.findall(r'"([^"]+)"', mask(ln))
              if len(q) >= 30]
    known = " ".join(mask(t) for t in F.TEMPLATES)
    assert all(q in known for q in quoted), [q for q in quoted if q not in known]
    # the headline, with its inner quotation, is one quoted sentence of section 5
    assert mask(F.T_HEADLINE) in quoted
    assert '(the main recipe; "the VLM" below), localizes the left ventricle' in F.T_HEADLINE


def test_fill_counts_fields():
    with pytest.raises(ValueError):
        F.fill(F.T_P1["above"], [])


@pytest.mark.parametrize("which", ["P1", "P2"])
@pytest.mark.parametrize("val,name", [(ABOVE, "above"), (INCL, "includes"), (BELOW, "below"),
                                      (g(0.1, 0.0, 0.2), "includes"), (g(-0.1, -0.2, 0.0), "includes")])
def test_p1_p2_sentence_by_interval_and_boundary(which, val, name):
    txt = F.build(base(**{which.lower(): val}))
    assert f"**{which}** (interval {F.SIDE_TEXT[name]})" in txt
    T = F.T_P1 if which == "P1" else F.T_P2
    vals = [val] if which == "P1" else [g(0.68, 0.58, 0.78), val]
    assert F.fill(T[name], vals) in txt


def test_always_added_parts():
    txt = F.build(base())
    assert ("This is one detector recipe, not a controlled ablation of the differences between "
            "the two models; LV mean IoU is 0.810 for the VLM and 0.885 for the detector.") in txt
    assert ("At 3 epochs the VLM follows 0.500 of the patient-specific part (mean IoU "
            "0.800); on the patient-specific part, 6 epochs minus 3 epochs is 0.050 (95% interval "
            "[-0.050, 0.150]).") in txt
    assert F.T_LOCALIZATION_EXTRA in txt
    assert ("With the other two detector seeds, detector minus VLM on the patient-specific part is "
            "0.100 and 0.230, and 0.155 (95% interval [0.020, 0.270]) against the mean of the "
            "three seeds; for the U-Net, 0.280 and 0.270, and 0.260 (95% interval [0.140, 0.380]).") in txt
    assert ("For the left atrium, comparator minus VLM on the patient-specific part is -0.084 (95% "
            "interval [-0.248, 0.082]) for the detector and -0.006 (95% interval [-0.156, 0.160]) "
            "for the U-Net; on mean IoU, 0.126 (95% interval [0.106, 0.148]) and 0.133 (95% "
            "interval [0.113, 0.155]).") in txt
    assert ("Leaving out any one patient, U-Net minus VLM on the patient-specific part ranges from "
            "0.187 to 0.247, and detector minus VLM from 0.113 to 0.209.") in txt
    assert ("The box-area change implied by the VLM's boxes is 0.800 (95% interval [0.700, 0.900]) "
            "of the true box-area change (U-Net 0.980).") in txt
    assert F.T_LIMITS in txt
    order = [txt.index(x) for x in ("**Localization**", "**Comparator seeds**", "**Left atrium**",
                                    "**One patient left out**", "**Consequence**", "**Limits**")]
    assert order == sorted(order)
    assert F.T_LOCALIZATION_EXTRA not in F.build(base(det_iou=g(0.01, 0.0, 0.02)))  # boundary


def test_not_run_and_not_interpretable():
    txt = F.build(base(seeds=("detector_seed1", "unet_seed1")))
    assert ("detector minus VLM on the patient-specific part is 0.100 and not run, and not run "
            "against the mean of the three seeds; for the U-Net, 0.280 and not run, and not run.") in txt
    assert "Comparator seeds: not run." in F.build(base(seeds=()))
    m = base()
    m["contrasts"][f"detector-{A}"]["la"]["r_sys_centered"] = {"interpretable": False}
    m["contraction"][A] = {"interpretable": False}
    m["leave_one_patient_out"]["P2: detector - VLM-A (main)"] = {"interpretable": False}
    txt = F.build(m)
    assert "on the patient-specific part is not interpretable for the detector" in txt
    assert "\nConsequence: not interpretable.\n" in txt
    assert "and detector minus VLM from not interpretable to not interpretable." in txt
    m = base()
    m["contrasts"][f"unet-{A}"]["lv"]["r_sys_centered"] = {"interpretable": False}
    assert "P1: not interpretable." in F.build(m)


def cvm(p1, p2):
    return {"meta": {},
            "contrasts": {"P1 (main, ep6): unet - vlm_ep6": {"lv": {"r_sys_centered": p1}},
                          "P2 (main, ep6): detector - vlm_ep6": {"lv": {"r_sys_centered": p2}}}}


def test_cross_validation():
    txt = F.build(base())                                   # no cross-validation
    assert txt.count(F.T_CV_NOT_DONE) == 1
    assert txt.index("**After P2**") < txt.index(F.T_CV_NOT_DONE) < txt.index("**Training length**")
    inc = cvm(ABOVE, ABOVE)
    inc["meta"]["missing_rows_allowed"] = True
    assert F.build(base(), inc).count(F.T_CV_NOT_DONE) == 1
    txt = F.build(base(p1=INCL), cvm(ABOVE, BELOW))
    assert F.T_CV_NOT_DONE not in txt
    cv1 = F.fill(F.T_CV, ["U-Net", ABOVE])
    assert cv1.startswith("In the 5-fold cross-validation over the 400 training patients (each "
                          "patient predicted by models trained on the other 320), U-Net minus VLM "
                          "on the patient-specific part is 0.200 (95% interval [0.100, 0.300];")
    assert F.fill(F.T_CV, ["detector", BELOW]) in txt
    assert cv1 + " In this secondary analysis the fold U-Nets followed more than the fold VLMs." in txt
    assert "In this secondary analysis the fold detectors followed less than the fold VLMs." in txt
    # placement: P1 sentence, its CV; P2, After P2, its CV
    i = [txt.index(x) for x in ("**P1**", "**Cross-validation, P1.**", "**P2**", "**After P2**",
                                "**Cross-validation, P2.**")]
    assert i == sorted(i)
    # the test interval alone chooses the P1 sentence
    assert "(interval includes 0)" in txt.split("**P1**")[1].split("\n")[0]
    txt = F.build(base(), cvm(INCL, g(0.1, 0.0, 0.2)))
    assert txt.count(F.T_CV_READ["includes"]) == 2               # also at the boundary
    txt = F.build(base(), cvm({"interpretable": False}, ABOVE))
    assert ("In the 5-fold cross-validation, U-Net minus VLM on the patient-specific part is not "
            "interpretable.") in txt and txt.count("In the 5-fold cross-validation over") == 1
    txt = F.build(base(), cvm(ABOVE, {"interpretable": False}))
    assert ("In the 5-fold cross-validation, detector minus VLM on the patient-specific part is "
            "not interpretable.") in txt


def with_arms(m, *arms):
    m = copy.deepcopy(m)
    for arm in arms:
        m["localization"][arm] = {"lv": {"mean_iou": g(0.8, 0.79, 0.81)}}
        m["responsiveness"][arm] = copy.deepcopy(m["responsiveness"][A])
    return m


def test_second_seed():
    assert "Second seed: not run." in F.build(base())
    m = with_arms(base(), "vlm_a_seed1_ep6")
    s1 = "vlm_a_seed1_ep6"
    m["contrasts"].update({f"unet-{s1}": {"lv": {"r_sys_centered": g(0.21, .1, .3)}},
                           f"detector-{s1}": {"lv": {"r_sys_centered": g(0.11, -.1, .3)}},
                           f"unet_seed1-{s1}": {"lv": {"r_sys_centered": g(0.22, .1, .3)}},
                           f"detector_seed1-{s1}": {"lv": {"r_sys_centered": g(0.12, -.1, .3)}}})
    assert ("With a second training seed the VLM follows 0.540 of the patient-specific part; U-Net "
            "minus VLM and detector minus VLM are 0.210 and 0.110 against the seed-0 comparators, "
            "and 0.220 and 0.120 against the seed-1 comparators.") in F.build(m)
    m2 = with_arms(base(seeds=()), s1)
    m2["contrasts"].update({k: v for k, v in m["contrasts"].items() if k.endswith(s1)
                            and not k.startswith(("unet_seed1", "detector_seed1"))})
    assert "and not run and not run against the seed-1 comparators." in F.build(m2)


def vt_metrics(val, iou_d=g(0.065, 0.054, 0.076)):
    vt = "vlm_a_vt_ep6"
    m = with_arms(base(), vt)
    m["contrasts"][f"{vt}-{A}"] = {"lv": {"r_sys_centered": val, "mean_iou": iou_d}}
    m["contrasts"][f"unet-{vt}"] = {"lv": {"r_sys_centered": g(0.001, -0.1, 0.1),
                                           "mean_iou": g(0.014, 0.008, 0.02)}}
    m["contrasts"][f"detector-{vt}"] = {"lv": {"r_sys_centered": g(-0.09, -0.2, 0.02),
                                               "mean_iou": g(0.011, 0.005, 0.017)}}
    return m


def test_vision_tower():
    assert "Vision tower: not run." in F.build(base())
    for val, sep in ((ABOVE, False), (INCL, True), (g(0.1, 0.0, 0.2), True), (BELOW, False)):
        txt = F.build(vt_metrics(val))
        first = F.fill(F.T_VT, [g(0.54, 0.44, 0.64), val, g(0.8, 0.79, 0.81),
                                g(0.065, 0.054, 0.076)])
        assert first in txt and first.endswith(
            "; seed 0 of each recipe, and the vision-tower recipe was trained once.")
        assert (F.T_VT_NOT_SEP in txt) is sep
        assert ("U-Net minus vision-tower run is 0.001 (95% interval [-0.100, 0.100]) on the "
                "patient-specific part and 0.014 (95% interval [0.008, 0.020]) on LV mean IoU; "
                "detector minus vision-tower run is -0.090 (95% interval [-0.200, 0.020]) and "
                "0.011 (95% interval [0.005, 0.017]).") in txt
        assert F.T_VT_UNET_NOT_SEP in txt          # U-Net minus vt includes 0 here
        i = [txt.index(x) for x in ("With LoRA also on the vision tower",
                                    "U-Net minus vision-tower run is", F.T_VT_UNET_NOT_SEP)]
        assert i == sorted(i)
    m = vt_metrics(ABOVE)
    m["contrasts"]["unet-vlm_a_vt_ep6"]["lv"]["r_sys_centered"] = g(0.2, 0.1, 0.3)
    assert F.T_VT_UNET_NOT_SEP not in F.build(m)
    # withheld R_sys numbers: replaced number by number (mean IoU is never withheld)
    m = vt_metrics({"interpretable": False})
    m["contrasts"]["unet-vlm_a_vt_ep6"]["lv"]["r_sys_centered"] = {"interpretable": False}
    txt = F.build(m)
    assert "Vision tower: not interpretable." not in txt
    assert "(vision-tower run minus main recipe not interpretable) and reaches LV mean IoU" in txt
    assert "U-Net minus vision-tower run is not interpretable on the patient-specific part" in txt
    assert F.T_VT_NOT_SEP not in txt and F.T_VT_UNET_NOT_SEP not in txt
    # comparators not run: "not run" in their slots
    m = vt_metrics(ABOVE)
    del m["localization"]["detector"]
    assert "detector minus vision-tower run is not run and not run." in F.build(m)


def vt2_metrics():
    m = with_arms(vt_metrics(ABOVE), "vlm_a_vt_seed1_ep6", "vlm_a_seed1_ep6")
    m["named_contrasts"].update({
        "vision-tower seeds mean - VLM-A seeds mean (main)": "two",
        "U-Net - vision-tower seeds mean (main)": "um"})
    m["contrasts"].update({"two": {"lv": {"r_sys_centered": g(0.21, 0.1, 0.32)}},
                           "um": {"lv": {"r_sys_centered": g(0.01, -0.09, 0.11)}}})
    return m


def test_vision_tower_second_seed():
    assert "Vision tower, second seed: not run." in F.build(base())
    txt = F.build(vt2_metrics())
    assert ("; seed 0 of each recipe." in txt and
            "vision-tower recipe was trained once" not in txt)
    assert ("A second training seed of the vision-tower recipe follows 0.540 of the "
            "patient-specific part and reaches LV mean IoU 0.800. Averaged over the two seeds of "
            "each recipe, vision-tower minus main recipe on the patient-specific part is 0.210 "
            "(95% interval [0.100, 0.320]); U-Net minus the mean of the two vision-tower seeds is "
            "0.010 (95% interval [-0.090, 0.110]).") in txt
    m = vt2_metrics()
    del m["localization"]["vlm_a_seed1_ep6"]                # the main recipe's second seed
    assert "on the patient-specific part is not run; U-Net minus the mean" in F.build(m)
    m = vt2_metrics()
    m["contrasts"]["two"]["lv"]["r_sys_centered"] = {"interpretable": False}
    m["contrasts"]["um"]["lv"]["r_sys_centered"] = {"interpretable": False}
    assert "\nVision tower, second seed: not interpretable.\n" in F.build(m)


def test_paragraph_order():
    txt = F.build(vt2_metrics(), cvm(ABOVE, ABOVE))
    marks = ["**Headline.**", "**P1**", "**Cross-validation, P1.**", "**P2**", "**After P2**",
             "**Cross-validation, P2.**", "**Training length**", "**Second seed**",
             "**Vision tower**", "**Vision tower, second seed**", "**Localization**",
             "**Comparator seeds**", "**Left atrium**", "**One patient left out**",
             "**Consequence**", "Label source: not run.", "**Limits**"]
    pos = [txt.index(x) for x in marks]
    assert pos == sorted(pos), [x for x, p in zip(marks, pos)]
    assert ("a Qwen2.5-VL-7B tuned with LoRA on its language model, vision tower frozen (the main "
            'recipe; "the VLM" below), localizes the left ventricle') in txt


def test_label_source():
    assert "Label source: not run." in F.build(base())
    b, c = "vlm_b_ep6", "vlm_c_ep6"
    for cb, ac, met in ((g(0.03, 0.01, 0.05), g(0.0, -0.02, 0.02), True),     # inclusive ends
                        (g(0.03, 0.01, 0.05), g(0.0, -0.021, 0.015), False),
                        (g(0.03, 0.0, 0.05), g(0.0, -0.01, 0.01), False)):    # cb not above 0
        m = with_arms(base(), b, c)
        m["contrasts"][f"{c}-{b}"] = {"lv": {"mean_iou": cb}}
        m["contrasts"][f"{A}-{c}"] = {"lv": {"mean_iou": ac}}
        txt = F.build(m)
        assert (F.fill(F.T_LABEL_SOURCE, [ac]) in txt) is met, txt
        assert ("Reported as measured" in txt) is (not met)


@pytest.mark.parametrize("L,name", [(g(-0.01, -0.05, 0.02), "includes"),
                                    (g(0.01, 0.0, 0.03), "includes"),
                                    (g(-0.1, -0.2, -0.05), "below")])
def test_outcome_d(L, name):
    txt = F.build(base(holds=False, L=L))
    assert F.fill(F.T_D[name], [L]) in txt
    assert "**Headline.**" not in txt and "**P1**" not in txt and "**P2**" not in txt
    assert "Clauses added" not in txt and "One patient left out" not in txt
    assert F.T_LIMITS in txt and "On LV mean IoU, detector minus VLM is" in txt
    assert "localization table for every arm with miss counts" in txt


def test_outcome_d_writes_nothing_for_the_vision_tower_run():
    """PRESPEC section 5: under outcome D the vision-tower run appears in the localization table
    only (localization.csv), so no sentence of the filler names it."""
    m = vt_metrics(g(0.1, 0.0, 0.2))
    m["precondition_L"].update(holds=False, lv_mean_iou_minus_prior=g(-0.01, -0.05, 0.02))
    txt = F.build(m)
    assert F.fill(F.T_D["includes"], [g(-0.01, -0.05, 0.02)]) in txt
    assert "vision" not in txt.lower(), txt
    assert "localization table for every arm" in txt


def test_validation_header():
    m = base()
    m["meta"]["split"] = "val"
    txt = F.build(m)
    assert "**validation split, not the test result.** (The sentence templates are for the test set.)" in txt
    assert "(sentence template is for the test set)" in txt


def test_runs_on_the_validation_analysis(tmp_path):
    src = os.path.join(REPO, "results", "val_session1", "metrics.json")
    if not os.path.isfile(src):
        pytest.skip("no validation analysis")
    r = subprocess.run([sys.executable, "-I", os.path.join(REPO, "scripts", "fill_wording.py"),
                        "--metrics", src, "--out", str(tmp_path / "w.md")], capture_output=True,
                       text=True)
    assert r.returncode == 0, r.stderr
    txt = (tmp_path / "w.md").read_text()
    assert "validation split, not the test result" in txt
    assert json.load(open(src))["meta"]["split"] == "val"


def test_withheld_sentence_is_replaced_by_its_name():
    ni = {"interpretable": False}
    m = base()
    m["contrasts"][f"unet-{A}"]["lv"]["r_sys_centered"] = ni
    m["contrasts"][f"detector-{A}"]["lv"]["r_sys_centered"] = ni
    m["contrasts"]["vlm_a_ep6-vlm_a_ep3"]["lv"]["r_sys_centered"] = ni
    for k in ("detector_seed1", "detector_seed2", "unet_seed1", "unet_seed2"):
        m["contrasts"][f"{k}-{A}"]["lv"]["r_sys_centered"] = ni
    m["contrasts"][f"mean(d)-{A}"]["lv"]["r_sys_centered"] = ni
    m["contrasts"][f"mean(u)-{A}"]["lv"]["r_sys_centered"] = ni
    m["leave_one_patient_out"] = {k: {"interpretable": False}
                                  for k in m["leave_one_patient_out"]}
    m["contraction"][A] = {"interpretable": False}
    m = with_arms(m, "vlm_a_vt_ep6", "vlm_a_seed1_ep6")
    m["contrasts"][f"vlm_a_vt_ep6-{A}"] = {"lv": {"r_sys_centered": ni}}
    for x in ("unet", "detector", "unet_seed1", "detector_seed1"):
        m["contrasts"][f"{x}-vlm_a_seed1_ep6"] = {"lv": {"r_sys_centered": ni}}
    txt = F.build(m)
    for name in ("P1", "P2", "Training length", "Comparator seeds", "One patient left out",
                 "Consequence", "Second seed"):
        assert f"\n{name}: not interpretable.\n" in txt, name
    # left atrium: its mean-IoU differences are never withheld, so only the numbers change
    m["contrasts"][f"detector-{A}"]["la"]["r_sys_centered"] = ni
    m["contrasts"][f"unet-{A}"]["la"]["r_sys_centered"] = ni
    assert "Left atrium: not interpretable." not in F.build(m)
    # several differences, only some withheld: the numbers only
    m2 = base()
    m2["contrasts"][f"detector_seed1-{A}"]["lv"]["r_sys_centered"] = ni
    t2 = F.build(m2)
    assert "Comparator seeds: not interpretable." not in t2
    assert "detector minus VLM on the patient-specific part is not interpretable and 0.230" in t2


def test_missing_cv_contrast_is_an_error():
    cv = cvm(ABOVE, ABOVE)
    del cv["contrasts"]["P2 (main, ep6): detector - vlm_ep6"]
    with pytest.raises(ValueError, match="absent"):
        F.build(base(), cv)


def test_zero_has_no_sign():
    assert F.num(-0.0004) == "0.000" and F.num(-0.0) == "0.000" and F.num(0.0004) == "0.000"
    assert F.num(-0.0006) == "-0.001"
    txt = F.build(base(p1=g(-0.0002, -0.0004, 0.2)))
    assert "-0.000" not in txt and "U-Net minus VLM 0.000, 95% interval [0.000, 0.200]" in txt


def test_vision_tower_comparators_not_run():
    m = vt_metrics(ABOVE)
    for arm in ("unet", "detector"):
        del m["localization"][arm]
    txt = F.build(m)
    line = [ln for ln in txt.splitlines() if ln.startswith("**Vision tower**")][0]
    assert line.endswith("vision-tower recipe was trained once. Vision tower comparators: not run.")
    assert "U-Net minus vision-tower run" not in txt and F.T_VT_UNET_NOT_SEP not in txt
