"""The final visuals (fth.figures, scripts/make_figures.py all_patients, scripts/make_gif.py --two-recipes): the
code imports; the number loaders return the values of the public result files (no CAMUS needed); the reading lines;
the refusals; case selection, excursions and clip loading on synthetic inputs; the checks of the printed clip numbers;
render tests of the evidence figure and of the page and e-mail clips on synthetic numbers and frames; and, only where
the caller has set FTH_UNSEAL_TEST=1 and the test session's inputs are on this machine, the same checks on the real
test set."""
import importlib.util
import json
import os
import re

import numpy as np
import pytest

from fth import figures as F
from fth import io as fio

from fake_camus import make_root

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(REPO, rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


AN = _load("analysis_for_final_visuals", "scripts/analyze.py")


# ---------------------------------------------------------------- imports and numbers
def test_scripts_import_and_expose_the_new_commands():
    mf = _load("make_figures_final", "scripts/make_figures.py")
    mg = _load("make_gif_final", "scripts/make_gif.py")
    assert callable(mf.cmd_all_patients) and callable(mg.two_recipes)
    for f in ("all_patients_figure", "check_agreement", "two_recipe_clip_frames", "mail_clip_frames", "save_two_recipe_gif",
              "save_mail_gif", "load_figure_numbers", "load_gif_case", "load_n_test_patients", "select_cases", "gif_candidates",
              "check_reading_lines", "excursion_points", "excursion_by_view", "view_rise", "ring_view", "clip_view_numbers",
              "check_clip_against_analysis", "clip_jitter_of", "clip_inputs", "use_lato"):
        assert callable(getattr(F, f)), f
    assert F.use_lato() in ("Lato", "DejaVu Sans")
    assert set(F.CLIP_PICK) == set(F.CLIP_MAIL_PICK) == {"median", "lowest"}


def test_numbers_come_from_the_result_files():
    ld = lambda p: json.load(open(os.path.join(REPO, p)))  # noqa: E731
    mt, mc = ld("results/test/metrics.json"), ld("results/cv/metrics_cv.json")
    mv, cc = ld("posthoc/vt_cv/results/metrics_vt_cv.json"), ld("posthoc/contraction_contrasts/results/contrasts.json")
    n = F.load_figure_numbers()
    node = lambda x: (x["est"], x["ci"][0], x["ci"][1])  # noqa: E731
    for key, arm in F.V_ARM_TEST.items():
        assert n["test"][key]["mean_iou"] == node(mt["localization"][arm]["lv"]["mean_iou"])
        if key not in ("prior", "zeroshot"):
            assert n["test"][key]["r_sys_centered"] == node(mt["responsiveness"][arm]["lv"]["centered"])
    assert n["cv"]["main"] == node(mc["arms"]["vlm_ep6"]["lv"]["r_sys_centered"])
    assert n["cv"]["unet"] == node(mc["arms"]["unet"]["lv"]["r_sys_centered"])
    assert n["cv"]["detector"] == node(mc["arms"]["detector"]["lv"]["r_sys_centered"])
    assert n["cv"]["vt"] == node(mv["arms"]["vlm_vt_ep6"]["lv"]["r_sys_centered"])
    for arm in ("vlm_a_ep6", "vlm_a_vt_ep6", "unet", "detector", "prior"):
        assert n["mae"][arm] == mt["contraction"][arm]["bottom_excursion_mm_mae"]
    for arm in ("vlm_a_ep6", "vlm_a_vt_ep6", "unet", "detector"):
        assert n["excursion_truth_mean_mm"][arm] == node(mt["contraction"][arm]["bottom_excursion_mm_truth_mean"])
    c = n["contrasts_r_sys_centered"]
    assert c["test"]["unet-main"] == node(mt["contrasts"]["unet-vlm_a_ep6"]["lv"]["r_sys_centered"])
    assert c["test"]["detector-main"] == node(mt["contrasts"]["detector-vlm_a_ep6"]["lv"]["r_sys_centered"])
    assert c["test"]["vt-main"] == node(mt["contrasts"]["vlm_a_vt_ep6-vlm_a_ep6"]["lv"]["r_sys_centered"])
    assert c["cv"]["unet-main"] == node(mc["contrasts"]["P1 (main, ep6): unet - vlm_ep6"]["lv"]["r_sys_centered"])
    assert c["cv"]["detector-main"] == node(mc["contrasts"]["P2 (main, ep6): detector - vlm_ep6"]["lv"]["r_sys_centered"])
    assert c["cv"]["vt-main"] == node(mv["contrasts"]["vision-tower - main recipe, ep6: vlm_vt_ep6 - vlm_ep6"]["lv"]["r_sys_centered"])
    d = [x for x in cc["contrasts"] if x["contrast"] == "vlm_a_vt_ep6 - vlm_a_ep6"
         and x["quantity"] == "bottom_excursion_mm_mae"][0]
    assert n["posthoc_diff_mae"] == d and d["post_hoc"] is True
    assert n["gif_case"] == mt["gif_case"] == F.load_gif_case()
    assert n["zeroshot_lv_queries"] == {"n_declined": mt["localization"]["zeroshot"]["lv"]["n_declined"],
                                        "n_queries": mt["localization"]["zeroshot"]["lv"]["n_queries"]}
    for key, arm in (("main", "vlm_a_ep6"), ("vt", "vlm_a_vt_ep6"), ("detector", "detector"), ("unet", "unet")):
        assert n["warp"][key] == node(mt["warp"][arm]["lv"]["110"]["ratio_uncentered"])
    assert n["warp_contrasts"]["unet-main"] == node(mt["contrasts"]["unet-vlm_a_ep6"]["lv"]["r_warp_110"])
    assert n["warp_contrasts"]["detector-main"] == node(mt["contrasts"]["detector-vlm_a_ep6"]["lv"]["r_warp_110"])
    bl = ld("posthoc/contraction_contrasts/results/average_change_baseline.json")
    assert n["baseline"]["mae"] == {"est": bl["baseline_mae"]["est"], "ci": bl["baseline_mae"]["ci"]}
    for c in bl["contrasts"]:
        assert n["baseline"]["contrasts"][c["contrast"].split(" - ")[0]] == {"est": c["est"], "ci": c["ci"]}
    assert set(n["baseline"]["contrasts"]) == {"vlm_a_ep6", "vlm_a_vt_ep6", "detector", "unet"}
    ag = ld("posthoc/agreement/results/agreement.json")
    jt = ld("posthoc/clip_jitter/results/clip_jitter.json")
    assert n["agreement"] == ag and ag["post_hoc"] is True
    assert n["jitter"] == {"n_clips": jt["n_clips"], "bottom_mm": {k: v["bottom"]["est"] for k, v in jt["means"].items()}}
    for arm in ("vlm_a_ep6", "vlm_a_vt_ep6", "detector", "unet"):
        assert n["ef_spearman"][arm] == node(mt["contraction"][arm]["patient_area_change_spearman_with_EF"])
    assert n["ef_spearman_reference"] == mt["contraction"]["vlm_a_ep6"]["truth_patient_area_change_spearman_with_EF"]["est"]
    F.check_reading_lines(n)   # the conditions the two reading lines of the figure state


def test_withheld_values_are_never_drawn():
    with pytest.raises(ValueError):
        F._v_node({"interpretable": False, "raw_not_interpretable": {"est": 0.1, "ci": [0, 0.2]}})


# ---------------------------------------------------------------- reading lines
def _lines_ok():
    return {"test": {k: (0.05, -0.05, 0.15) for k in ("unet-main", "detector-main", "vt-main")},
            "cv": {k: (0.15, 0.10, 0.20) for k in ("unet-main", "detector-main", "vt-main")}}


@pytest.mark.parametrize("split,key", [(s, k) for s in ("test", "cv") for k in ("unet-main", "detector-main", "vt-main")])
def test_reading_lines_refuse_each_false_condition(split, key):
    n = {"contrasts_r_sys_centered": _lines_ok()}
    F.check_reading_lines(n)
    n["contrasts_r_sys_centered"][split][key] = (0.2, 0.05, 0.35) if split == "test" else (0.05, -0.01, 0.1)
    with pytest.raises(ValueError):
        F.check_reading_lines(n)


def test_reading_lines_count_an_interval_end_at_zero_as_including_zero():
    n = {"contrasts_r_sys_centered": _lines_ok()}
    n["contrasts_r_sys_centered"]["test"]["unet-main"] = (0.1, 0.0, 0.2)      # includes 0 (PRESPEC)
    F.check_reading_lines(n)
    n["contrasts_r_sys_centered"]["cv"]["vt-main"] = (0.1, 0.0, 0.2)        # not above 0
    with pytest.raises(ValueError):
        F.check_reading_lines(n)


# ---------------------------------------------------------------- refusals without the flag
def test_test_split_readers_refuse_without_the_flag(monkeypatch, tmp_path):
    monkeypatch.delenv("FTH_UNSEAL_TEST", raising=False)
    for call in (lambda: F.load_test_analysis(str(tmp_path)),
                 lambda: F.clip_inputs(str(tmp_path), str(tmp_path), "patient0001")):
        with pytest.raises(SystemExit) as e:
            call()
        assert "FTH_UNSEAL_TEST=1" in str(e.value)


# ---------------------------------------------------------------- case selection (synthetic)
class _Arm:
    def __init__(self, boxes):
        self.boxes = boxes

    def covers(self, s, cond=None):
        return True

    def get(self, fkey, s, cond=None):
        b = self.boxes.get(fkey)
        return ("box" if b is not None else "declined"), b


class _Data:
    def __init__(self, frames, pairs, root="unused", spacing=0.3):
        self.frames, self.pairs, self.root, self._sp = frames, pairs, root, spacing

    def spacing_y(self, pid, view):
        return self._sp


class _An:
    def __init__(self, d, arms):
        self.d, self.arms = d, arms


ED_BOX = [0.2, 0.2, 0.8, 0.8]
DT = np.array([0.0, 0.0, 0.0, -0.1])   # the reference bottom edge rises by 0.1


def _synthetic_views(specs):
    """specs: (pid, view, IQ, ratio or None for a zero reference change, ref at ES present)."""
    frames, pairs, boxes = [], [], {}
    for pid, view, iq, ratio, es_ref in specs:
        ref_es = None if not es_ref else list(np.add(ED_BOX, DT if ratio is not None else 0))
        for ph, ref in (("ED", ED_BOX), ("ES", ref_es)):
            fk = f"{pid}_{view}_{ph}"
            frames.append({"fkey": fk, "pid": pid, "view": view, "IQ": iq, "H": 400, "ref": {"lv": ref}})
        boxes[f"{pid}_{view}_ED"] = ED_BOX
        boxes[f"{pid}_{view}_ES"] = list(np.add(ED_BOX, (ratio or 0) * DT))
        pairs.append((len(frames) - 2, len(frames) - 1))
    return frames, pairs, boxes


def test_case_selection_on_synthetic_views(monkeypatch):
    specs = [("p1", "4CH", "Good", 0.5, True), ("p2", "4CH", "Good", 0.2, True),
             ("p3", "4CH", "Good", 0.2, True),            # ties with p2: testing-list order decides
             ("p4", "4CH", "Good", 0.9, True),
             ("p5", "2CH", "Good", -1.0, True),           # not a four-chamber view
             ("p6", "4CH", "Poor", -1.0, True),           # not ImageQuality Good
             ("p7", "4CH", "Good", -2.0, True),           # half-sequence inconsistent with the .cfg
             ("p8", "4CH", "Good", -3.0, False),          # reference at ES missing
             ("p9", "4CH", "Good", None, True)]           # zero reference change: ratio not finite
    frames, pairs, boxes = _synthetic_views(specs)
    hs = lambda root, pid, view, want_img=True: {"lv_area_consistent": pid != "p7"}  # noqa: E731
    monkeypatch.setattr(fio, "load_half_sequence", hs)
    monkeypatch.setattr(AN, "load_half_sequence", hs)
    an = _An(_Data(frames, pairs), {"vlm_a_ep6": _Arm(boxes)})
    cands = F.gif_candidates(AN, an)
    assert [c[0] for c in cands] == ["p1", "p2", "p3", "p4"]
    assert np.allclose([c[1] for c in cands], [0.5, 0.2, 0.2, 0.9])
    g = AN.gif_case(an, "vlm_a_ep6")
    sel = F.select_cases(AN, an, g)
    # even count (4): the lower of the two middle values; sorted p2, p3, p1, p4 -> p3
    assert sel["median"]["pid"] == "p3" and sel["n_eligible"] == 4
    assert sel["lowest"]["pid"] == "p2"            # tie with p3 broken by testing-list order
    assert sel["lowest"]["ratio_vlm_a_ep6"] == pytest.approx(0.2)
    bad = dict(g, pid="p1")
    with pytest.raises(SystemExit):
        F.select_cases(AN, an, bad)


def test_excursion_points_follow_the_analysis_pair_loop():
    specs = [("p1", "4CH", "Good", 0.5, True), ("p2", "2CH", "Good", 1.0, True), ("p3", "4CH", "Good", 0.2, False)]
    frames, pairs, boxes = _synthetic_views(specs)
    boxes["p2_2CH_ES"] = None                       # a missing box: the pair is excluded
    et, ep = F.excursion_points(_Data(frames, pairs, spacing=0.3), _Arm(boxes))
    assert len(et) == len(ep) == 1                  # p3 has no reference at ES, p2 has no box
    assert et[0] == pytest.approx(0.1 * 400 * 0.3) and ep[0] == pytest.approx(0.5 * 0.1 * 400 * 0.3)


# ---------------------------------------------------------------- clip loading (synthetic CAMUS)
def _clip_rows(path, pid, view, idxs, missing=()):
    with open(path, "w") as f:
        for i in idxs:
            if i in missing:
                continue
            st = "declined" if i == 2 else "box"
            row = {"pid": pid, "view": view, "struct": "lv", "cond": F.CLIP_COND, "phase": f"f{i}",
                   "status": st, "box_norm": [0.1, 0.2 + 0.01 * i, 0.6, 0.7] if st == "box" else None}
            f.write(json.dumps(row) + "\n")


def _opt_in():
    if os.environ.get("FTH_UNSEAL_TEST") != "1":
        pytest.skip("the clip loader refuses without FTH_UNSEAL_TEST=1; run with it set to include this test")


def test_clip_inputs_on_synthetic_camus(tmp_path):
    """Synthetic tree only; runs when the caller has set FTH_UNSEAL_TEST=1 (the test never sets it)."""
    _opt_in()
    root = make_root(tmp_path, train=["patient0001"], val=[], n_seq=6, reverse_pids=("patient0001",))
    rd = tmp_path / "out"
    (rd / "preds").mkdir(parents=True)
    for f in ("clips_vlm_a_test.jsonl", "clips_vlm_a_vt_test.jsonl"):
        _clip_rows(rd / "preds" / f, "patient0001", "4CH", range(6))
    clip = F.clip_inputs(str(rd), root, "patient0001", "4CH")
    assert clip["order"] == [5, 4, 3, 2, 1, 0]        # stored ES -> ED; ED -> ES from the .cfg indices
    H, W = clip["frames"][0].shape
    assert clip["boxes"]["main"][0] == pytest.approx([0.1 * W, 0.25 * H, 0.6 * W, 0.7 * H])
    assert clip["boxes"]["vt"][3] is None             # stored frame 2 was declined
    assert len(clip["ref"]) == len(clip["contours"]) == 6 and clip["mm_x"] == clip["mm_y"] == 1.0
    _clip_rows(rd / "preds" / "clips_vlm_a_vt_test.jsonl", "patient0001", "4CH", range(6), missing=(4,))
    with pytest.raises(SystemExit) as e:
        F.clip_inputs(str(rd), root, "patient0001", "4CH")
    assert "lack frames [4]" in str(e.value)


def test_the_seal_check_catches_each_form():
    flag = "FTH_" + "UNSEAL_TEST"
    for bad in (f'monkeypatch.setenv("{flag}", "1")', f'os.environ["{flag}"] = "1"', f"os.environ['{flag}']='1'",
                f'os.environ.update({{"{flag}": "1"}})', f'os.environ.setdefault("{flag}", "1")', f'os.putenv("{flag}", "1")'):
        assert any(re.search(p, bad) for p in _seal_patterns()), bad
    for fine in (f'os.environ.get("{flag}") != "1"', f'monkeypatch.delenv("{flag}", raising=False)', f'os.environ["{flag}"] == "1"'):
        assert not any(re.search(p, fine) for p in _seal_patterns()), fine


def _seal_patterns():
    flag = "FTH_" + "UNSEAL_TEST"
    return [r"setenv\(\s*['\"]" + flag, r"os\.environ\s*\[\s*['\"]" + flag + r"['\"]\s*\]\s*=(?!=)",
            r"os\.environ\.(update|setdefault)\([^)]*" + flag, r"putenv\(\s*['\"]" + flag]


def test_no_test_here_lifts_the_seal_itself():
    for rel in ("tests/test_final_visuals.py", "posthoc/contraction_contrasts/tests/test_contraction_contrasts.py",
                "posthoc/contraction_contrasts/tests/test_average_change_baseline.py", "posthoc/agreement/tests/test_agreement.py",
                "posthoc/clip_jitter/tests/test_clip_jitter.py", "tests/test_readme_numbers.py", "tests/test_project_page.py"):
        src = open(os.path.join(REPO, rel)).read()
        for pat in _seal_patterns():   # setenv, os.environ[...] = ..., os.environ.update/setdefault, putenv
            assert not re.search(pat, src), (rel, pat)


# ---------------------------------------------------------------- the clips (synthetic)
def _synthetic_clip(n=5):
    """Constant frames (the last, end-systole, bright; the others dark), boxes whose bottom edges move, contours of a
    box mask; and the numbers a clip prints, consistent with the boxes."""
    H, W = 400, 480
    ref, main, vt, frames, conts = [], [], [], [], []
    for k in range(n):
        ref.append([150.0, 80.0, 330.0, 330.0 - 10 * k])
        main.append([152.0, 82.0, 328.0, 328.0 + 6 * k + (3 if k % 2 else 0)])    # opposite to the reference, jittery
        vt.append([148.0, 78.0, 332.0, 332.0 - 8 * k])                          # with it, smooth
        frames.append(np.full((H, W), 250 if k == n - 1 else 20, np.uint8))
        msk = np.zeros((H, W), np.uint8)
        msk[80:330 - 10 * k, 150:330] = 1
        conts.append(F.lv_contour(msk))
    clip = {"frames": frames, "ref": ref, "boxes": {"main": main, "vt": vt}, "contours": conts, "mm_x": 0.3, "mm_y": 0.3}
    rise = {k: (b[0][3] - b[-1][3]) * 0.3 for k, b in (("ref", ref), ("main", main), ("vt", vt))}
    nv = {"pid": "p1", "view": "4CH", "rise": rise, "share": {"main": -0.23, "vt": 0.79}, "iou_es": {"main": 0.81, "vt": 0.96},
          "jitter": {k: F.clip_jitter_of(clip, k) for k in ("main", "vt")},
          "gap": {k: abs(rise[k] - rise["ref"]) for k in ("main", "vt")}}
    return clip, nv


def test_the_clip_numbers_must_equal_the_analysis_values():
    clip, nv = _synthetic_clip()
    rise = nv["rise"]
    F.check_clip_against_analysis(clip, rise)                                  # equal: passes
    F.check_clip_against_analysis(clip, dict(rise, vt=rise["vt"] + 1.9e-3))   # inside the tolerance
    for k in ("ref", "main", "vt"):
        with pytest.raises(ValueError) as e:
            F.check_clip_against_analysis(clip, dict(rise, **{k: rise[k] + 0.01}))
        assert f"clip {k}" in str(e.value) and "analysis" in str(e.value)
    for draw in (lambda c, v: F.two_recipe_clip_frames(c, v, "pick"), lambda c, v: F.mail_clip_frames(c, v, "pick")):
        with pytest.raises(ValueError):                                        # the drawing refuses too
            draw(clip, dict(nv, rise=dict(rise, main=rise["main"] + 0.5)))


def test_the_gap_and_the_jitter_must_equal_their_sources():
    clip, nv = _synthetic_clip()
    with pytest.raises(ValueError) as e:
        F.two_recipe_clip_frames(clip, dict(nv, gap=dict(nv["gap"], vt=nv["gap"]["vt"] + 0.1)), "pick")
    assert "gap" in str(e.value)
    with pytest.raises(ValueError) as e:
        F.two_recipe_clip_frames(clip, dict(nv, jitter=dict(nv["jitter"], main=nv["jitter"]["main"] + 1e-6)), "pick")
    assert "jitter" in str(e.value)


def test_a_missing_box_in_any_frame_is_refused():
    clip, nv = _synthetic_clip()
    clip["ref"][1] = None
    with pytest.raises(ValueError) as e:
        F.two_recipe_clip_frames(clip, nv, "pick")
    assert "no reference box in frame(s) [1]" in str(e.value)
    clip, nv = _synthetic_clip()
    clip["boxes"]["vt"][2] = None
    with pytest.raises(ValueError) as e:
        F.mail_clip_frames(clip, nv, "pick")
    assert "without a box" in str(e.value)


def test_share_text():
    assert F.clip_share_text(-0.2314) == "−23%" and F.clip_share_text(0.7865) == "79%" and F.clip_share_text(-0.004) == "0%"


def _gif_frames(path):
    from PIL import Image
    im = Image.open(path)
    durs = []
    for i in range(im.n_frames):
        im.seek(i)
        durs.append(im.info["duration"])
    return im.n_frames, durs


@pytest.mark.parametrize("version", ["page", "page_title", "mail"])
def test_clip_frames_durations_and_end_state_first(tmp_path, version):
    clip, nv = _synthetic_clip(n=4)
    if version == "mail":
        seq = F.mail_clip_frames(clip, nv, F.CLIP_MAIL_PICK["lowest"].format(n=28, n_patients=50))
        size, panel = (600, 508), (slice(130, 300), slice(30, 250))
    else:
        seq = F.two_recipe_clip_frames(clip, nv, F.CLIP_PICK["lowest"].format(n=28, n_patients=50), title=(version == "page_title"))
        top = 0 if version == "page_title" else F.CLIP_TITLE_PX
        size, panel = (1200, 974 - top), (slice(300 - top, 560 - top), slice(60, 300))
    assert len(seq) == 4 and seq[0].size == size
    # the end state comes first: its echo panels show the bright end-systolic frame, the others the dark ones
    mean = lambda im: float(np.asarray(im.convert("L"))[panel].mean())  # noqa: E731
    assert mean(seq[0]) > 150 and all(mean(im) < 100 for im in seq[1:])
    gif = tmp_path / "c.gif"
    (F.save_mail_gif if version == "mail" else F.save_two_recipe_gif)(seq, str(gif))
    n, durs = _gif_frames(gif)
    assert n == 4 and durs == ([2400, 520, 190, 190] if version == "mail" else [2200, 520, 190, 190])


def test_clip_view_numbers_on_stub_analysis(tmp_path):
    specs = [("p1", "4CH", "Good", 0.4, True)]
    frames, pairs, boxes = _synthetic_views(specs)
    d = _Data(frames, pairs, spacing=0.3)
    vt_boxes = dict(boxes, p1_4CH_ES=list(np.add(ED_BOX, 0.9 * DT)))
    arms = {"vlm_a_ep6": _Arm(boxes), "vlm_a_vt_ep6": _Arm(vt_boxes)}
    csvp = tmp_path / "jit.csv"
    csvp.write_text("patient,view,model,n_frames,bottom_edge_mm,four_edge_mean_mm\n"
                    "p1,4CH,vlm_a_ep6,10,1.25,1.5\np1,4CH,vlm_a_vt_ep6,10,0.5,0.6\n")
    case = {"pid": "p1", "view": "4CH", "ratio_vlm_a_ep6": 0.4}
    nv = F.clip_view_numbers(d, arms, "p1", "4CH", case, str(csvp))
    assert nv["share"]["main"] == pytest.approx(0.4) and nv["share"]["vt"] == pytest.approx(0.9)
    assert nv["jitter"] == {"main": 1.25, "vt": 0.5}
    assert nv["gap"]["main"] == pytest.approx(abs(nv["rise"]["main"] - nv["rise"]["ref"]))
    from fth import metrics as M
    assert nv["iou_es"]["main"] == pytest.approx(M.frame_iou(boxes["p1_4CH_ES"], frames[1]["ref"]["lv"]))
    assert nv["iou_es"]["vt"] == pytest.approx(M.frame_iou(vt_boxes["p1_4CH_ES"], frames[1]["ref"]["lv"]))
    with pytest.raises(ValueError):                    # the share of VLM-A must equal figures/cases.json
        F.clip_view_numbers(d, arms, "p1", "4CH", dict(case, ratio_vlm_a_ep6=0.41), str(csvp))


# ---------------------------------------------------------------- the evidence figure (synthetic)
def _synthetic_figure_inputs():
    rng = np.random.default_rng(3)
    keys = [(f"p{i:02d}", v) for i in range(30) for v in ("2CH", "4CH")]
    et = rng.uniform(3, 13, len(keys))
    scatter, agreement = {}, {"arms": {}}
    for j, arm in enumerate(("vlm_a_ep6", "vlm_a_vt_ep6", "detector", "unet")):
        ep = et + rng.normal(0.2 * j, 1.0 + j, len(keys))
        scatter[arm] = {q: (float(a), float(b)) for q, a, b in zip(keys, et, ep)}
        dd = np.array([scatter[arm][q][1] - scatter[arm][q][0] for q in sorted(keys)])
        agreement["arms"][arm] = {"bias_mm": dd.mean(), "sd_mm": dd.std(ddof=1), "half_width_mm": 1.96 * dd.std(ddof=1),
                                  "limits_mm": [dd.mean() - 1.96 * dd.std(ddof=1), dd.mean() + 1.96 * dd.std(ddof=1)]}
    e0 = np.array([scatter["vlm_a_ep6"][q][0] for q in sorted(keys)])
    const = {"2CH": 8.4, "4CH": 8.2}
    db = np.array([const[q[1]] for q in sorted(keys)]) - e0
    agreement["average_rise_baseline"] = {"constants_mm": const, "bias_mm": db.mean(), "sd_mm": db.std(ddof=1),
                                          "half_width_mm": 1.96 * db.std(ddof=1),
                                          "limits_mm": [db.mean() - 1.96 * db.std(ddof=1), db.mean() + 1.96 * db.std(ddof=1)]}
    agreement["image_blind_box"] = {"bias_mm": -e0.mean()}
    t = lambda e: (e, e - 0.1, e + 0.1)  # noqa: E731
    test = {k: {"mean_iou": t(0.8), "r_sys_centered": t(0.65)} for k in ("main", "vt", "detector", "unet")}
    test["prior"] = {"mean_iou": t(0.58)}
    nums = {"test": test, "cv": {k: t(0.75) for k in ("main", "vt", "detector", "unet")},
            "contrast_unet_main_r_sys_centered": (0.1, -0.04, 0.23), "contrasts_r_sys_centered": _lines_ok(),
            "mae": {a: {"est": float(np.mean([abs(v[1] - v[0]) for v in scatter[a].values()]))} for a in scatter},
            "baseline": {"mae": {"est": float(np.abs(db).mean())}}, "agreement": agreement,
            "excursion_truth_mean_mm": {"vlm_a_ep6": (float(e0.mean()), 0, 0)},
            "ef_spearman": {a: t(0.6) for a in scatter}, "ef_spearman_reference": 0.89,
            "jitter": {"n_clips": 28, "bottom_mm": {"reference": 0.09, "vlm_a_ep6": 1.69, "vlm_a_vt_ep6": 0.85, "detector": 0.52, "unet": 0.33}}}
    cases = {"lowest": {"pid": "p03", "view": "4CH"}, "median": {"pid": "p07", "view": "4CH"}}
    return nums, scatter, cases


def test_all_patients_figure_renders_on_synthetic_numbers(tmp_path):
    from PIL import Image
    nums, scatter, cases = _synthetic_figure_inputs()
    out = tmp_path / "fig.png"
    F.all_patients_figure(nums, scatter, cases, str(out))
    assert Image.open(out).size == (2 * F.FIG_WD, 2 * F.FIG_HD) == (1676, 1528)


@pytest.mark.parametrize("what", ["mae", "bias", "sd", "limits", "half_width", "baseline", "baseline_half_width", "baseline_limits",
                                  "image_blind"])
def test_all_patients_figure_refuses_numbers_that_differ_from_the_points(tmp_path, what):
    nums, scatter, cases = _synthetic_figure_inputs()
    a = nums["agreement"]
    if what == "mae":
        nums["mae"]["unet"]["est"] += 1e-6
    elif what == "bias":
        a["arms"]["detector"]["bias_mm"] += 1e-6
    elif what == "sd":
        a["arms"]["vlm_a_vt_ep6"]["sd_mm"] += 1e-6
    elif what == "limits":
        a["arms"]["vlm_a_ep6"]["limits_mm"][1] += 1e-6
    elif what == "half_width":
        a["arms"]["detector"]["half_width_mm"] = 3.0          # the value the figure prints largest
    elif what == "baseline":
        a["average_rise_baseline"]["bias_mm"] += 1e-6
    elif what == "baseline_half_width":
        a["average_rise_baseline"]["half_width_mm"] += 1e-6
    elif what == "baseline_limits":
        a["average_rise_baseline"]["limits_mm"][0] += 1e-6      # the dotted lines drawn in every panel
    else:
        a["image_blind_box"]["bias_mm"] += 1e-6
    with pytest.raises(ValueError):
        F.all_patients_figure(nums, scatter, cases, str(tmp_path / "f.png"))


def test_the_rings_must_be_views_of_the_scatter(tmp_path):
    nums, scatter, cases = _synthetic_figure_inputs()
    with pytest.raises(ValueError):
        F.all_patients_figure(nums, scatter, dict(cases, median={"pid": "p99", "view": "4CH"}), str(tmp_path / "f.png"))


def test_the_ringed_views_are_those_of_the_selection(tmp_path):
    sel = {"rule": "r", "n_eligible": 3, "median": {"pid": "p1", "view": "4CH"}, "lowest": {"pid": "p2", "view": "4CH"}}
    assert F.ring_view(sel) == ("p2", "4CH")
    cj = tmp_path / "cases.json"
    cj.write_text(json.dumps(sel))
    assert F.ring_view(sel, str(cj)) == ("p2", "4CH")
    cj.write_text(json.dumps(dict(sel, lowest={"pid": "p3", "view": "4CH"})))
    with pytest.raises(SystemExit):
        F.ring_view(sel, str(cj))


def test_excursion_by_view_and_view_rise():
    specs = [("p1", "4CH", "Good", 0.5, True), ("p2", "4CH", "Good", -1.0, True)]
    frames, pairs, boxes = _synthetic_views(specs)
    d = _Data(frames, pairs, spacing=0.3)
    by = F.excursion_by_view(d, _Arm(boxes))
    assert list(by) == [("p1", "4CH"), ("p2", "4CH")]
    et, ep = F.excursion_points(d, _Arm(boxes))
    assert list(et) == [v[0] for v in by.values()] and list(ep) == [v[1] for v in by.values()]
    vt = dict(boxes, p2_4CH_ES=list(np.add(ED_BOX, 0.3 * DT)))
    r = F.view_rise(d, {"vlm_a_ep6": _Arm(boxes), "vlm_a_vt_ep6": _Arm(vt)}, "p2", "4CH")
    assert r["ref"] == pytest.approx(12.0) and r["main"] == pytest.approx(-12.0) and r["vt"] == pytest.approx(3.6)
    with pytest.raises(ValueError):
        F.view_rise(d, {"vlm_a_ep6": _Arm(boxes), "vlm_a_vt_ep6": _Arm(vt)}, "p9", "4CH")


# ---------------------------------------------------------------- the real test set (opt-in)
def _real_inputs():
    if os.environ.get("FTH_UNSEAL_TEST") != "1":
        pytest.skip("reads the test split: run with FTH_UNSEAL_TEST=1 to include it")
    rd = os.path.join(REPO, "data", "reproduce", "test", "out")
    need = [os.path.join(rd, "derived", "index_test.json"), os.path.join(rd, "preds", "vlm_a_ep6_test.jsonl"),
            os.path.join(REPO, "data", "camus", "database_split", "subgroup_testing.txt")]
    if not all(os.path.exists(p) for p in need):
        pytest.skip("the test session's inputs are not on this machine")
    cwd = os.getcwd()
    os.chdir(REPO)
    try:
        A, data, arms, an = F.load_test_analysis(rd)
    finally:
        os.chdir(cwd)
    return rd, A, data, arms, an


def test_case_selection_returns_the_median_case():
    """Needs FTH_UNSEAL_TEST=1 from the caller, the test session's outputs and the reader's CAMUS
    copy; skipped otherwise (the test never lifts the seal itself)."""
    rd, A, data, arms, an = _real_inputs()
    g = F.load_gif_case()
    sel = F.select_cases(A, an, g)
    assert (sel["median"]["pid"], sel["median"]["view"]) == (g["pid"], g["view"])
    assert sel["median"]["ratio_vlm_a_ep6"] == g["ratio"]
    assert sel["n_eligible"] == g["n_candidates"]
    assert sel["lowest"]["ratio_vlm_a_ep6"] <= sel["median"]["ratio_vlm_a_ep6"]
    saved = json.load(open(os.path.join(REPO, "figures", "cases.json")))
    assert saved == sel
    assert F.ring_view(sel, os.path.join(REPO, "figures", "cases.json")) == (saved["lowest"]["pid"], saved["lowest"]["view"])


def test_real_clips_give_the_printed_values():
    """The two committed clips: the numbers they print come through the analysis path and posthoc/clip_jitter, and
    the clip frames give the same excursions, gap and jitter."""
    rd, A, data, arms, an = _real_inputs()
    sel = F.select_cases(A, an, F.load_gif_case())
    for k in ("lowest", "median"):
        c = sel[k]
        clip = F.clip_inputs(rd, data.root, c["pid"], c["view"])
        nv = F.clip_view_numbers(data, arms, c["pid"], c["view"], c, os.path.join(REPO, "posthoc", "clip_jitter", "results", "clip_jitter_per_clip.csv"))
        F._clip_geometry(clip, nv)
        if k == "median":   # the top caption of README.md and index.html: "where both recipes follow 81% of the change"
            shown = {F.clip_share_text(nv["share"][m]) for m in ("main", "vt")}
            assert len(shown) == 1
            text = "where both recipes follow %s of the change" % shown.pop()
            for doc in ("README.md", "index.html"):
                assert text in open(os.path.join(REPO, doc), encoding="utf-8").read(), doc


def test_real_figure_points_equal_the_result_files():
    rd, A, data, arms, an = _real_inputs()
    nums = F.load_figure_numbers()
    scatter = {a: F.excursion_by_view(data, arms[a]) for a in ("vlm_a_ep6", "vlm_a_vt_ep6", "detector", "unet")}
    F.check_agreement(nums, scatter)


def test_the_overlap_check_finds_a_text_on_a_box_edge():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(4, 4), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(100, 0)
    ax.text(10, 50, "over the edge", fontsize=10, va="center")                 # crosses x = 20
    ax.text(60, 90, "clear", fontsize=10, va="center")
    hits = F.panel_text_overlaps(fig, ax, {"box": [20, 20, 40, 80]}, np.zeros((0, 2)), {"edge at ED": (55, 95, 10)})
    plt.close(fig)
    assert hits == [("over the edge", "box")]


def test_real_clips_put_no_text_on_a_box_edge_or_the_outline():
    """The end state of the two page clips and of the e-mail clip of both views: no text of an echo panel touches a
    box edge, the model's bottom edge at end-diastole or the outline (opt-in: reads the test split)."""
    import matplotlib.pyplot as plt
    rd, A, data, arms, an = _real_inputs()
    sel = F.select_cases(A, an, F.load_gif_case())
    csvp = os.path.join(REPO, "posthoc", "clip_jitter", "results", "clip_jitter_per_clip.csv")
    for k in ("lowest", "median"):
        c = sel[k]
        clip = F.clip_inputs(rd, data.root, c["pid"], c["view"])
        nv = F.clip_view_numbers(data, arms, c["pid"], c["view"], c, csvp)
        for layout in ("page", "mail"):
            captured, orig = [], plt.close
            plt.close = lambda fig=None: captured.append(fig)
            try:
                cur, yl = F._clip_geometry(clip, nv)
                with plt.rc_context(F._v_rc(F.use_lato())):
                    if layout == "page":
                        F._two_recipe(clip, nv, cur, yl, "pick", False, plt)
                    else:
                        F._mail_clip(clip, nv, cur, yl, "pick", 1.0, plt)
            finally:
                plt.close = orig
            fig, n = captured[0], len(clip["frames"])
            for key, ax in zip(("main", "vt"), [a for a in fig.axes if a.images][:2]):
                b0, bi = clip["boxes"][key][0], clip["boxes"][key][n - 1]
                hits = F.panel_text_overlaps(fig, ax, {"model": bi, "reference": clip["ref"][n - 1]},
                                             np.asarray(clip["contours"][n - 1]) + 0.5, {"edge at ED": (b0[0], b0[2], b0[3])})
                assert hits == [], (k, layout, key, hits)
            for f in captured:
                orig(f)



def test_the_ring_labels_touch_no_line_and_no_ring(tmp_path):
    """The labels of the two rings in the first agreement panel are placed where they touch no limit line, no
    dotted baseline line, the zero line or a ring; a label with no free place raises."""
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(3, 3), dpi=200)
    ax = fig.add_axes([0.1, 0.1, 0.8, 0.8])
    ax.set_xlim(-3, 18.5)
    ax.set_ylim(-17, 17)
    R = fig.canvas.get_renderer()
    lines = [-11.0, 12.3, -5.3, 6.5, 0.0]
    ann = F._place_ring_label(fig, R, ax, "median clip", 8.0, -0.8, lines, [(8.0, -0.8), (6.2, -14.6)], F.V_DARK)
    bb = ann.get_window_extent(R)
    for v in lines:
        y = ax.transData.transform((0, v))[1]
        assert not (bb.y0 - 1 <= y <= bb.y1 + 1), v
    with pytest.raises(ValueError):
        F._place_ring_label(fig, R, ax, "x" * 200, 8.0, -0.8, lines, [], F.V_DARK)
    plt.close(fig)
