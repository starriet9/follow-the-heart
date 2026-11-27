"""Figure and GIF renderers on synthetic inputs (no CAMUS data, Agg backend)."""
import json
import os

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from fake_camus import synthetic_frame  # noqa: E402
from fth import figures as F  # noqa: E402


def node(est, lo=None, hi=None):
    return {"est": est, "ci": [est - 0.05 if lo is None else lo, est + 0.05 if hi is None else hi],
            "n_resamples_nonfinite": 0, "excludes_0": True}


def gated(ok, body):
    return {"interpretable": True, **body} if ok else {"interpretable": False,
                                                       "raw_not_interpretable": body}


def fake_metrics():
    """Arms: prior, zs (not interpretable), vlm, det (marked not interpretable), unet."""
    iou = {"prior": (0.56, 0.41), "zs": (0.13, 0.08), "vlm": (0.80, 0.71), "det": (0.50, 0.45),
           "unet": (0.89, 0.85)}
    interp = {"zs": False, "vlm": True, "det": False, "unet": True}
    r = {"zs": (0.0, 0.0, 0.3), "vlm": (0.5, 0.72, 0.69), "det": (0.9, 0.9, 0.9),
         "unet": (0.81, 0.96, 1.12)}
    m = {"localization": {}, "responsiveness": {}, "warp": {}, "contraction": {},
         "interpretable": {"prior": {"lv": True, "la": True}},
         "meta": {"split": "val", "n_patients": 4, "n_frames": 16, "n_resamples": 50}}
    for a, (lv, la) in iou.items():
        m["localization"][a] = {"lv": {"mean_iou": node(lv)}, "la": {"mean_iou": node(la)}}
    for a, ok in interp.items():
        m["interpretable"][a] = {"lv": ok, "la": ok}
        c, u, w = r[a]
        m["responsiveness"][a] = {"lv": gated(ok, {"centered": node(c), "uncentered": node(u)})}
        m["warp"][a] = {"lv": {"110": gated(ok, {"ratio_uncentered": node(w)})}}
        m["contraction"][a] = gated(ok, {"area_change_ratio_of_means": node(0.8),
                                         "area_change_spearman_with_truth": node(0.4)})
    return m


ARMS = [("Zero-shot VLM", "zs"), ("Fine-tuned VLM", "vlm"), ("Detector", "det"),
        ("U-Net", "unet"), ("Missing arm", "nope")]


def test_main_figure_skips_not_interpretable(tmp_path):
    m = fake_metrics()
    out = F.main_figure(m, ARMS, str(tmp_path / "fig_main"), watermark="test only",
                        formats=("png", "svg"))
    for f in out["files"]:
        assert os.path.getsize(f) > 1000
    assert out["rows"] == ["Zero-shot VLM", "Fine-tuned VLM", "Detector", "U-Net"]
    # the detector is marked not interpretable: it is in the IoU panel but not in R
    assert out["iou"]["Detector"]["lv"][0] == pytest.approx(0.50)
    assert set(out["resp_drawn"]) == {"Fine-tuned VLM", "U-Net"}
    assert "Detector" not in out["resp"] and "Zero-shot VLM" not in out["resp"]
    assert set(out["not_interpretable"]) == {"Zero-shot VLM", "Detector"}
    assert out["resp"]["U-Net"]["warp"][0] == pytest.approx(1.12)   # above 1 is allowed
    assert out["prior"]["la"][0] == pytest.approx(0.41)


def test_main_figure_png_size_and_budget(tmp_path):
    from PIL import Image
    out = F.main_figure(fake_metrics(), ARMS, str(tmp_path / "m"), formats=("png",))
    im = Image.open(out["files"][0])
    assert im.size == (1600, 700)
    assert os.path.getsize(out["files"][0]) < 300_000


def test_colors_follow_the_model():
    c = F.assign_colors([("Fine-tuned VLM", "vlm_a"), ("U-Net", "unet"), ("Detector", "det")])
    c2 = F.assign_colors([("U-Net", "unet"), ("Fine-tuned VLM", "vlm_a")])
    assert c["U-Net"] == c2["U-Net"] and c["Fine-tuned VLM"] == c2["Fine-tuned VLM"]
    assert len(set(c.values())) == 3
    cc = F.checkpoint_colors(["ep1", "ep2", "ep3"])
    assert cc["ep3"] == c["Fine-tuned VLM"] and len(set(cc.values())) == 3


def test_scatter_and_dose(tmp_path):
    m = fake_metrics()
    rng = np.random.default_rng(0)
    t = rng.uniform(0.1, 0.6, 30)
    pts = {"Fine-tuned VLM": (t, 0.6 * t + rng.normal(0, 0.05, 30), 1, 0),
           "Detector": (t, t, 0, 0), "U-Net": (t, np.r_[t[:-1], -2.0], 0, 0)}
    arms = [("Fine-tuned VLM", "vlm"), ("Detector", "det"), ("U-Net", "unet")]
    out = F.scatter_figure(pts, m, arms, str(tmp_path / "s.png"), watermark="test")
    assert os.path.getsize(out["files"][0]) > 1000
    assert out["panels"]["Detector"]["drawn"] is False
    assert out["panels"]["U-Net"]["n_outside"] == 1
    assert out["panels"]["Fine-tuned VLM"]["ratio"][0] == pytest.approx(0.8)
    d = F.dose_figure(m, [("ep1", "zs"), ("ep3", "vlm"), ("U-Net", "unet")],
                      str(tmp_path / "d.png"), path_labels=["ep1", "ep3"])
    assert os.path.getsize(d["files"][0]) > 1000
    assert d["skipped"] == ["ep1"] and set(d["points"]) == {"ep3", "U-Net"}


def test_contraction_points_counts_missing():
    idx = []
    for pid in ("p1", "p2"):
        for v in ("2CH", "4CH"):
            idx.append({"split": "val", "pid": pid, "view": v, "phase": "ED",
                        "box_px": {"lv": [0, 0, 10, 10]}})
            idx.append({"split": "val", "pid": pid, "view": v, "phase": "ES",
                        "box_px": {"lv": [0, 0, 8, 10]}})
    preds = {(f"{p}_{v}_{ph}", "lv", "clean"): {"box": [0, 0, 0.5, 0.5] if ph == "ED"
                                                else [0, 0, 0.45, 0.5]}
             for p in ("p1", "p2") for v in ("2CH", "4CH") for ph in ("ED", "ES")}
    preds[("p2_4CH_ES", "lv", "clean")] = {"box": None}
    t, p, n_excl, n_ref = F.contraction_points(idx, preds, "val", ["p1", "p2"])
    assert len(t) == 3 and n_excl == 1 and n_ref == 0
    assert t[0] == pytest.approx(0.2) and p[0] == pytest.approx(0.1)


# ------------------------------------------------------------------ GIF
def es_first_clip(T=6):
    """A synthetic half-sequence stored ES -> ED: frame T-1 is ED (largest LV)."""
    frames, masks = [], []
    for i in range(T):
        shrink = 0.7 + 0.3 * i / (T - 1)          # grows with i: ES at 0, ED at T-1
        img, msk = synthetic_frame(H=200, W=240, shrink=shrink, seed=i)
        frames.append(img)
        masks.append(msk)
    frames, masks = np.stack(frames), np.stack(masks)
    ed, es = T - 1, 0
    lv = (masks == 1).sum((1, 2))
    return {"frames": frames, "masks": masks, "ed_idx": ed, "es_idx": es, "ed_first": False,
            "n_frames": T, "lv_area_consistent": bool(lv[ed] > lv[es])}


def test_clip_order_es_first():
    assert F.clip_order(5, 0) == [5, 4, 3, 2, 1, 0]
    assert F.clip_order(0, 3) == [0, 1, 2, 3]
    assert F.loop_order(5, 0) == [5, 4, 3, 2, 1, 0, 1, 2, 3, 4]
    assert F.subsample([5, 4, 3, 2, 1, 0], 2) == [5, 3, 1, 0]


def test_render_clip_runs_ed_to_es(tmp_path):
    seq = es_first_clip()
    T, H, W = seq["masks"].shape
    ref = {}
    for i in range(T):
        ys, xs = np.nonzero(seq["masks"][i] == 1)
        ref[i] = [xs.min() / W, ys.min() / H, (xs.max() + 1) / W, (ys.max() + 1) / H]
    gap = dict(ref)
    del gap[2]                                     # a missing box breaks the trace
    frames, durs, info = F.render_clip(seq, [("Model 1", ref), ("Model 2", gap)],
                                       prior_norm=[0.3, 0.1, 0.7, 0.6], banner="synthetic",
                                       caption="test clip", width_px=240)
    assert info["order"] == [5, 4, 3, 2, 1, 0]                 # ED first, then toward ES
    assert info["loop"][0] == seq["ed_idx"] and info["loop"][T - 1] == seq["es_idx"]
    tr = info["traces"]
    assert tr["reference"][0] == pytest.approx(1.0) and tr["reference"][-1] < 1.0
    assert np.all(np.diff(tr["reference"]) <= 1e-9)            # LV box shrinks ED -> ES
    assert np.isnan(tr["Model 2"][info["order"].index(2)])
    assert len(frames) == len(durs) == len(info["loop"])
    assert frames[0].shape[1] == 240
    p = F.save_gif(frames, durs, str(tmp_path / "c.gif"), fixed_colors=F.GIF_FIXED)
    from PIL import Image
    im = Image.open(p)
    assert im.n_frames == len(frames)
    s = F.render_stills(seq, [("Model 1", ref)], None, str(tmp_path / "s.png"), banner="x")
    assert [n for n, _ in s["picks"]] == ["ED", "mid", "ES"] and s["picks"][0][1] == 5


def test_render_clip_refuses_inconsistent():
    seq = es_first_clip()
    seq["lv_area_consistent"] = False
    with pytest.raises(ValueError, match="not eligible"):
        F.render_clip(seq, [], width_px=200)


def test_clip_prediction_rows_roundtrip(tmp_path):
    rows = [F.clip_row("p1", "4CH", i, [0.1, 0.1, 0.5, 0.6] if i != 1 else None)
            for i in range(3)]
    rows.append(F.clip_row("p1", "4CH", 0, [0.2, 0.2, 0.3, 0.3], struct="la"))
    rows.append(F.clip_row("p2", "4CH", 0, [0.2, 0.2, 0.3, 0.3]))
    p = tmp_path / "c.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    got = F.read_clip_predictions(str(p), "p1", "4CH", 3)
    assert got == {0: [0.1, 0.1, 0.5, 0.6], 1: None, 2: [0.1, 0.1, 0.5, 0.6]}
    assert rows[0]["qid"] == "p1_4CH_f00|lv|clip" and rows[0]["phase"] == "f00"
    bad = dict(rows[0], qid="p1_4CH_f01|lv|clip")
    p.write_text(json.dumps(bad) + "\n")
    with pytest.raises(ValueError):
        F.read_clip_predictions(str(p), "p1", "4CH", 3)
