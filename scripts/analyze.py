"""Analysis of prediction files for one split (SPEC sections 5-6, PRESPEC sections 3-6).

Usage (from the repository root):
    .venv/bin/python -I scripts/analyze.py --split val \
        --index data/derived/index_trainval.json --prior results/prior_train.json \
        --arm vlm_a=preds/vlm_a_val.jsonl --arm unet=preds/unet_val.jsonl ... \
        --warp-truth data/derived/warp_truth_val.json --out results/<name>/ \
        [--contrast X-Y ...] [--gif-arm vlm_a] [--root data/camus]
    For the test split (single pre-specified run, FTH_UNSEAL_TEST=1): --split test
        --index data/derived/index_test.json (built by scripts/build_index.py --split test)
        --warp-truth data/derived/warp_truth_test.json

The prior (image-blind, fitted on the training split; `--prior`) is always an arm, named
"prior". A second prior fitted on the evaluated frames ("prior_ref") is reported for reference
only (localization). Every interval is a patient-level paired cluster bootstrap (2,000
resamples, seed 0, percentile 95%), with one resample matrix shared by all arms and contrasts.

Outputs in --out: metrics.json (everything), localization.csv, responsiveness.csv, fig2b.csv,
walls.csv, contraction.csv, contrasts.csv, breakdowns.csv, summary.md. Aggregates only: no
per-frame reference boxes are written.

The split is read through fth.io.load_split(); the test split is only available when a human
sets FTH_UNSEAL_TEST=1 for the single pre-specified run.
"""
import argparse
import csv
import json
import os
import time

import numpy as np

from fth import PHASES, VIEWS
from fth import metrics as M
from fth import stats as S
from fth.boxes import norm_box
from fth.io import DEFAULT_ROOT, load_frame, load_half_sequence, load_pixel_spacing, load_split
from fth.predio import CLEAN, parse_cond, read_predictions, read_warp_truth, warp_cond
from fth.prior import fit_prior
from fth.share import share_table
from fth.walls import SIDE_TO_STRUCT

CORE_STRUCTS = ("lv", "la", "wall_l", "wall_r")
WALLS = ("wall_l", "wall_r")
CHAMBERS = ("lv", "la")
CENTER_HIT_STRUCTS = ("lv", "la")
SKILL_STRUCTS = ("la",)          # prior not saturated (SPEC 5.2)
WARP_SCALES = (1.10, 0.90)       # 1.10 primary, 0.90 sensitivity
PRIOR, PRIOR_REF = "prior", "prior_ref"
MYO_LABEL = 2
NOT_INTERP = "not interpretable"

# Arm names carry the training length (vlm_a_ep3, vlm_a_ep6, vlm_a_seed1_ep6, vlm_a_vt_ep3, ...).
# The main length E comes from results/main_recipe.json (scripts/pipeline/choose_main_recipe.py);
# the other length is analyzed as a named secondary arm.
DEFAULT_MAIN_RECIPE = "results/main_recipe.json"


def named_contrasts(E):
    """(label, A, B) for A - B, each on every metric of CONTRAST_METRICS where both arms have it.
    P1 = U-Net - VLM-A(main), P2 = detector - VLM-A(main)."""
    O = 9 - E
    a, s1, vt = f"vlm_a_ep{E}", f"vlm_a_seed1_ep{E}", f"vlm_a_vt_ep{E}"
    return (
        ("P1: U-Net - VLM-A (main)", "unet", a),
        ("P2: detector - VLM-A (main)", "detector", a),
        ("U-Net - detector", "unet", "detector"),
        ("VLM-A epoch 6 - epoch 3", "vlm_a_ep6", "vlm_a_ep3"),
        ("vision-tower arm - VLM-A (main)", vt, a),
        ("U-Net - vision-tower arm (main)", "unet", vt),
        ("detector - vision-tower arm (main)", "detector", vt),
        ("vision-tower arm seed 1 - VLM-A (main)", f"vlm_a_vt_seed1_ep{E}", a),
        ("P1, seed 1 VLM vs seed-0 U-Net", "unet", s1),
        ("P2, seed 1 VLM vs seed-0 detector", "detector", s1),
        ("P1, seed 1 VLM vs seed-1 U-Net", "unet_seed1", s1),
        ("P2, seed 1 VLM vs seed-1 detector", "detector_seed1", s1),
        ("P1, other length", "unet", f"vlm_a_ep{O}"),
        ("P2, other length", "detector", f"vlm_a_ep{O}"),
        ("label source: VLM-C - VLM-B (main)", f"vlm_c_ep{E}", f"vlm_b_ep{E}"),
        ("label source: VLM-A - VLM-C (main)", a, f"vlm_c_ep{E}"),
    ) + tuple((lab, x, a) for lab, x in COMPARATOR_SEEDS)


# Comparator seeds (PRESPEC section 2, named secondary): P1 / P2 with the other U-Net / detector
# seeds, and against the mean over the three seeds of their R_sys (LV, centered). Always listed;
# a row reads "not available" when a seed's predictions are absent.
COMPARATOR_SEEDS = (("P1, U-Net seed 1 - VLM-A (main)", "unet_seed1"),
                    ("P1, U-Net seed 2 - VLM-A (main)", "unet_seed2"),
                    ("P2, detector seed 1 - VLM-A (main)", "detector_seed1"),
                    ("P2, detector seed 2 - VLM-A (main)", "detector_seed2"))
SEED_MEANS = (("P1, mean of the three U-Net seeds - VLM-A (main)",
               ("unet", "unet_seed1", "unet_seed2")),
              ("P2, mean of the three detector seeds - VLM-A (main)",
               ("detector", "detector_seed1", "detector_seed2")))
SEED_MEAN_METRICS = ("r_sys_centered",)


def mean_key(arms, b):
    return f"mean({'+'.join(arms)})-{b}"


def side_key(arms):
    return arms[0] if len(arms) == 1 else f"mean({'+'.join(arms)})"


def vt_seed_means(E):
    """Second vision-tower seed (PRESPEC section 2): the mean of the two vision-tower seeds minus
    the mean of the two main-recipe seeds, and U-Net minus the mean of the two vision-tower
    seeds, on LV centered R_sys."""
    vt, vt1 = f"vlm_a_vt_ep{E}", f"vlm_a_vt_seed1_ep{E}"
    return (("vision-tower seeds mean - VLM-A seeds mean (main)", (vt, vt1),
             (f"vlm_a_ep{E}", f"vlm_a_seed1_ep{E}")),
            ("U-Net - vision-tower seeds mean (main)", ("unet",), (vt, vt1)))


def named_metrics(label):
    """(struct, metric, role) rows written for a named contrast (PRESPEC section 2 / SPEC
    section 6): P1/P2 on LV centered R_sys (primary) plus LV mean IoU, uncentered R_sys, R_warp
    1.10 and the 0.90 sensitivity check, and for the LA on centered R_sys and mean IoU (left
    atrium); the comparator-seed contrasts on LV centered R_sys; the other named contrasts on LV
    centered R_sys and, where the documents name it, LV mean IoU."""
    if label.startswith(("P1: ", "P2: ")):
        return [("lv", "r_sys_centered", "primary"), ("lv", "mean_iou", "named secondary"),
                ("lv", "r_sys_uncentered", "named secondary"),
                ("lv", "r_warp_110", "named secondary"),
                ("lv", "r_warp_090", "sensitivity (warp 0.90)"),
                ("la", "r_sys_centered", "named secondary (left atrium)"),
                ("la", "mean_iou", "named secondary (left atrium)")]
    if label in dict(COMPARATOR_SEEDS) or label in dict(SEED_MEANS):
        return [("lv", "r_sys_centered", "named secondary (comparator seed)")]
    if label in ("vision-tower seeds mean - VLM-A seeds mean (main)",
                 "U-Net - vision-tower seeds mean (main)"):
        return [("lv", "r_sys_centered", "named secondary (vision-tower seeds)")]
    if label.startswith(("U-Net - detector", "VLM-A epoch 6", "vision-tower", "label source",
                         "U-Net - vision-tower", "detector - vision-tower")):
        return [("lv", "r_sys_centered", "named secondary"), ("lv", "mean_iou", "named secondary")]
    return [("lv", "r_sys_centered", "named secondary")]


def share_arms(E):
    """Arms for the share of the prior-to-U-Net distance (descriptive)."""
    O = 9 - E
    return (f"vlm_a_ep{E}", f"vlm_a_ep{O}", f"vlm_a_vt_ep{E}", f"vlm_a_vt_ep{O}", "detector")
CONTRAST_METRICS = ("mean_iou", "r_sys_uncentered", "r_sys_centered", "r_warp_110", "r_warp_090")
GATED_METRICS = ("r_sys_uncentered", "r_sys_centered", "r_warp_110", "r_warp_090")


def wkey(scale):
    return f"{int(round(scale * 100)):03d}"


# ====================================================================== data
class Data:
    def __init__(self, split, index_path, root, prior_path, warp_truth_path):
        self.split, self.root = split, root
        patients = load_split(root, include_test=(split == "test"))[split]
        recs = [r for r in json.load(open(index_path)) if r["split"] == split]
        rmap = {(r["pid"], r["view"], r["phase"]): r for r in recs}
        extra = {r["pid"] for r in recs} - set(patients)
        if extra:
            raise ValueError(f"index has {len(extra)} {split} patients not in the split list")
        self.boot = S.Bootstrap(patients)
        self.patients = patients
        self.frames = []
        for pid in patients:
            for v in VIEWS:
                for ph in PHASES:
                    r = rmap.get((pid, v, ph))
                    if r is None:
                        raise ValueError(f"index lacks {pid} {v} {ph}")
                    self.frames.append({
                        "pid": pid, "view": v, "phase": ph, "fkey": f"{pid}_{v}_{ph}",
                        "pi": self.boot.pindex[pid], "W": r["W"], "H": r["H"],
                        "IQ": r["ImageQuality"], "EF": r["EF"],
                        "ref": {s: norm_box(b, r["W"], r["H"]) for s, b in r["box_px"].items()}})
        self.fidx = {f["fkey"]: i for i, f in enumerate(self.frames)}
        self.index_structs = tuple(recs[0]["box_px"].keys())
        pj = json.load(open(prior_path))
        self.prior = pj["prior_normalized_boxes_train"]
        self.prior_ref, self.prior_ref_n = fit_prior(recs, [s for s in self.index_structs])
        self.warp_truth = read_warp_truth(warp_truth_path) if warp_truth_path else {}
        self.warp_scales = sorted({k[2] for k in self.warp_truth}, reverse=True)
        # pairs: one per patient-view, (ED frame index, ES frame index)
        self.pairs = []
        for pid in patients:
            for v in VIEWS:
                self.pairs.append((self.fidx[f"{pid}_{v}_ED"], self.fidx[f"{pid}_{v}_ES"]))
        self._myo = None
        self._spacing = None

    def myo_mask(self, i):
        if self._myo is None:
            self._myo = {}
        if i not in self._myo:
            f = self.frames[i]
            _, m = load_frame(self.root, f["pid"], f["view"], f["phase"], want_img=False)
            self._myo[i] = m == MYO_LABEL
        return self._myo[i]

    def spacing_y(self, pid, view):
        if self._spacing is None:
            self._spacing = {}
        if (pid, view) not in self._spacing:
            self._spacing[(pid, view)] = load_pixel_spacing(self.root, pid, view, "ED")[1]
        return self._spacing[(pid, view)]


class Arm:
    """Predictions of one arm: get(frame_key, struct, cond) -> (status, box or None)."""

    def __init__(self, name, preds, info=None, source=None):
        self.name, self.preds, self.info, self.source = name, preds, info or {}, source
        self.covered = {(k[1], k[2]) for k in preds}

    def covers(self, struct, cond=CLEAN):
        return (struct, cond) in self.covered

    def get(self, fkey, struct, cond=CLEAN):
        p = self.preds.get((fkey, struct, cond))
        return ("missing", None) if p is None else (p["status"], p["box"])


def prior_arm(name, prior, data, structs):
    preds = {}
    for f in data.frames:
        for s in structs:
            b = prior[f"{f['view']}/{s}"]
            preds[(f["fkey"], s, CLEAN)] = {"status": "box", "box": list(b)}
            if s in CHAMBERS:
                for sc in data.warp_scales:
                    preds[(f["fkey"], s, warp_cond(s, sc))] = {"status": "box", "box": list(b)}
    return Arm(name, preds, source="image-blind prior")


# ====================================================================== helpers
def status_counts(statuses):
    keys = ("box", "declined", "unparseable", "zero_area", "none", "missing")
    n = len(statuses)
    c = {k: int(sum(st == k for st in statuses)) for k in keys}
    out = {f"n_{k}": c[k] for k in keys}
    out["n_queries"] = n
    for k in keys:
        out[f"rate_{k}"] = c[k] / n if n else float("nan")
    return out


def gate(result, ok):
    """Apply SPEC 5.8 to a result dict."""
    if ok:
        return {"interpretable": True, **result}
    return {"interpretable": False, "raw_not_interpretable": result}


def subset_X(boot, pidx, cols, sel):
    sel = np.asarray(sel, bool)
    return boot.per_patient(np.asarray(pidx)[sel], np.asarray(cols)[sel])


# ====================================================================== analysis
class Analysis:
    def __init__(self, data, arms, structs):
        self.d, self.arms, self.structs = data, arms, structs
        self.B = data.boot
        self.suff = {}          # (arm, struct, metric) -> (X, f) for contrasts
        self.out = {"localization": {}, "center_hit": {}, "walls": {}, "fig2b": {},
                    "responsiveness": {}, "warp": {}, "contraction": {}, "breakdowns": {},
                    "queries": {}, "interpretable": {}}
        self.clean = {}         # (arm, struct) -> item arrays

    # -------------------------------------------------------------- clean per-frame items
    def clean_items(self, arm, s):
        key = (arm.name, s)
        if key in self.clean:
            return self.clean[key]
        d = self.d
        it = {"i": [], "pi": [], "view": [], "iq": [], "status": [], "box": [], "iou": [],
              "ch": [], "cin": [], "frac": []}
        n_ref_missing = 0
        for i, f in enumerate(d.frames):
            ref = f["ref"].get(s)
            if ref is None:
                n_ref_missing += 1
                continue
            st, b = arm.get(f["fkey"], s)
            it["i"].append(i)
            it["pi"].append(f["pi"])
            it["view"].append(f["view"])
            it["iq"].append(f["IQ"])
            it["status"].append(st)
            it["box"].append(b)
            it["iou"].append(M.frame_iou(b, ref))
            it["ch"].append(M.center_hit(b, ref))
            if s in WALLS:
                c, fr = M.wall_scores(b, d.myo_mask(i))
                it["cin"].append(c)
                it["frac"].append(fr)
        for k in ("iou", "ch", "cin", "frac"):
            it[k] = np.array(it[k], float)
        it["pi"] = np.array(it["pi"], int)
        it["view"] = np.array(it["view"])
        it["iq"] = np.array(it["iq"])
        it["n_ref_missing"] = n_ref_missing
        self.clean[key] = it
        return it

    def mean_X(self, it, values, sel=None):
        sel = np.ones(len(it["pi"]), bool) if sel is None else sel
        cols = np.stack([np.asarray(values, float), np.ones(len(values))], 1)
        return subset_X(self.B, it["pi"], cols, sel)

    # -------------------------------------------------------------- 1, 2: localization
    def localization(self, arm, s, prior_arm_):
        it = self.clean_items(arm, s)
        pit = self.clean_items(prior_arm_, s)
        res = {"n_frames": len(it["pi"]), "n_ref_missing": it["n_ref_missing"],
               **status_counts(it["status"])}
        for name, vals, pvals in (("mean_iou", it["iou"], pit["iou"]),
                                  ("recall50", it["iou"] >= 0.5, pit["iou"] >= 0.5),
                                  ("recall75", it["iou"] >= 0.75, pit["iou"] >= 0.75)):
            X, Xp = self.mean_X(it, vals), self.mean_X(pit, pvals)
            res[name] = self.B.boot(X, S.f_mean)
            if arm.name != prior_arm_.name:
                res[f"{name}_minus_prior"] = self.B.boot_diff(X, S.f_mean, Xp, S.f_mean)
            if name == "mean_iou":
                self.suff[(arm.name, s, "mean_iou")] = (X, S.f_mean)
        self.out["localization"].setdefault(arm.name, {})[s] = res
        if s in CENTER_HIT_STRUCTS:
            X, Xp = self.mean_X(it, it["ch"]), self.mean_X(pit, pit["ch"])
            ch = {"center_hit": self.B.boot(X, S.f_mean)}
            if arm.name != prior_arm_.name:
                ch["center_hit_minus_prior"] = self.B.boot_diff(X, S.f_mean, Xp, S.f_mean)
                if s in SKILL_STRUCTS:
                    Xs = self.B.per_patient(it["pi"], np.stack(
                        [it["ch"], pit["ch"], np.ones(len(it["ch"]))], 1))
                    ch["skill"] = self.B.boot(Xs, S.f_skill)
            self.out["center_hit"].setdefault(arm.name, {})[s] = ch

    # -------------------------------------------------------------- 3: walls
    def walls(self, arm, prior_arm_):
        sides = [s for s in WALLS if arm.covers(s) and s in self.structs]
        if not sides:
            return
        res = {}
        groups = {s: [(s, None)] for s in sides}
        if len(sides) == 2:
            groups["walls_pooled"] = [(s, None) for s in sides]
        for v in VIEWS:
            for s in sides:
                groups[f"{v}/{SIDE_TO_STRUCT[v][s]}"] = [(s, v)]
        for gname, members in groups.items():
            parts = {"pi": [], "cin": [], "frac": [], "iou": [], "pcin": [], "pfrac": [],
                     "piou": []}
            for s, v in members:
                it, pit = self.clean_items(arm, s), self.clean_items(prior_arm_, s)
                sel = np.ones(len(it["pi"]), bool) if v is None else it["view"] == v
                parts["pi"].append(it["pi"][sel])
                for k in ("cin", "frac", "iou"):
                    parts[k].append(it[k][sel])
                    parts["p" + k].append(pit[k][sel])
            P = {k: np.concatenate(x) for k, x in parts.items()}
            g = {"n": int(len(P["pi"]))}
            for k, label in (("cin", "center_in_myo_mask"), ("frac", "frac_box_on_myo_mask"),
                             ("iou", "iou_segment_box")):
                ones = np.ones(len(P["pi"]))
                X = self.B.per_patient(P["pi"], np.stack([P[k], ones], 1))
                Xp = self.B.per_patient(P["pi"], np.stack([P["p" + k], ones], 1))
                g[label] = self.B.boot(X, S.f_mean)
                if arm.name != prior_arm_.name:
                    g[f"{label}_minus_prior"] = self.B.boot_diff(X, S.f_mean, Xp, S.f_mean)
            res[gname] = g
        self.out["walls"][arm.name] = res

    # -------------------------------------------------------------- 4: Fig. 2b style r
    def fig2b(self, arm, s):
        it = self.clean_items(arm, s)
        d = self.d
        dp, dt, pi = [], [], []
        n_excl = 0
        for k, i in enumerate(it["i"]):
            b = it["box"][k]
            if b is None:
                n_excl += 1
                continue
            f = d.frames[i]
            pb = M.box_features(d.prior[f"{f['view']}/{s}"])
            dp.append(M.box_features(b) - pb)
            dt.append(M.box_features(f["ref"][s]) - pb)
            pi.append(f["pi"])
        res = {"n_used": len(pi), "n_excluded_missing_box": n_excl}
        if pi:
            dp, dt, pi = np.array(dp), np.array(dt), np.array(pi)
            for j, feat in enumerate(M.FEATURES):
                X = self.B.per_patient(pi, S.pearson_columns(dp[:, j], dt[:, j]))
                res[feat] = self.B.boot(X, S.f_pearson)
        self.out["fig2b"].setdefault(arm.name, {})[s] = res

    # -------------------------------------------------------------- 5: R_sys
    def sys_pairs(self, arm, s, sel_pair=None):
        """dp, dt (n x 4), view index, patient index, n_missing for ED->ES pairs."""
        d = self.d
        dp, dt, vi, pi, iq = [], [], [], [], []
        n_missing = n_ref_missing = 0
        for (ied, ies) in d.pairs:
            fe, fs = d.frames[ied], d.frames[ies]
            if fe["ref"].get(s) is None or fs["ref"].get(s) is None:
                n_ref_missing += 1
                continue
            _, b0 = arm.get(fe["fkey"], s)
            _, b1 = arm.get(fs["fkey"], s)
            p, miss = M.pred_delta(b0, b1)
            n_missing += miss
            dp.append(p)
            dt.append(M.delta(fe["ref"][s], fs["ref"][s]))
            vi.append(VIEWS.index(fe["view"]))
            pi.append(fe["pi"])
            iq.append(fe["IQ"])
        return {"dp": np.array(dp).reshape(-1, 4), "dt": np.array(dt).reshape(-1, 4),
                "vi": np.array(vi, int), "pi": np.array(pi, int), "iq": np.array(iq),
                "n_missing": n_missing, "n_ref_missing": n_ref_missing}

    def r_X(self, P, n_groups_view=len(VIEWS)):
        """Per-patient (n_pat x G x 5) statistics, G = view x edge."""
        cols = M.r_columns(P["dp"], P["dt"])                    # n x 4 x 5
        full = np.zeros((len(P["pi"]), n_groups_view, 4, 5))
        full[np.arange(len(P["pi"])), P["vi"]] = cols
        return self.B.per_patient(P["pi"], full.reshape(len(P["pi"]), -1, 5))

    def r_sys(self, arm, s):
        P = self.sys_pairs(arm, s)
        X = self.r_X(P)
        res = {"n_pairs": int(len(P["pi"])), "n_pairs_missing_box_dpred0": int(P["n_missing"]),
               "n_pairs_ref_missing": int(P["n_ref_missing"])}
        edge_of_group = np.tile(np.arange(4), len(VIEWS))
        for centered, lab in ((False, "uncentered"), (True, "centered")):
            f = M.make_f_r(centered)
            res[lab] = self.B.boot(X, f)
            self.suff[(arm.name, s, f"r_sys_{lab}")] = (X, f)
            for e, en in enumerate(M.EDGES):
                res[f"{lab}_{en}_{M.EDGE_NAMES[en]}"] = self.B.boot(
                    X, M.make_f_r(centered, edge_of_group == e))
        return res

    # -------------------------------------------------------------- 6: R_warp
    def r_warp(self, arm, s, scale):
        cond = warp_cond(s, scale)
        if not arm.covers(s, cond) or not arm.covers(s):
            return None
        d = self.d
        dp, dt, pi, ious, statuses = [], [], [], [], []
        n_missing = n_no_truth = 0
        for f in d.frames:
            wt = d.warp_truth.get((f["fkey"], s, round(scale, 2)))
            ref = f["ref"].get(s)
            if wt is None or ref is None:
                n_no_truth += 1
                continue
            st_w, bw = arm.get(f["fkey"], s, cond)
            _, bc = arm.get(f["fkey"], s)
            p, miss = M.pred_delta(bc, bw)
            n_missing += miss
            dp.append(p)
            dt.append(M.delta(ref, wt))
            pi.append(f["pi"])
            ious.append(M.frame_iou(bw, wt))
            statuses.append(st_w)
        pi = np.array(pi, int)
        cols = M.r_columns(np.array(dp), np.array(dt))          # n x 4 x 5 (groups = edges)
        X = self.B.per_patient(pi, cols)
        f = M.make_f_r(False)
        res = {"n_frames": int(len(pi)), "n_missing_box_dpred0": int(n_missing),
               "n_frames_without_warp_truth": int(n_no_truth),
               "ratio_uncentered": self.B.boot(X, f),
               "warped_status": status_counts(statuses)}
        self.suff[(arm.name, s, f"r_warp_{wkey(scale)}")] = (X, f)
        Xi = self.B.per_patient(pi, np.stack([ious, np.ones(len(ious))], 1))
        iou_res = self.B.boot(Xi, S.f_mean)
        return res, iou_res

    # -------------------------------------------------------------- 7: contraction (LV)
    def contraction(self, arm, s="lv"):
        d = self.d
        rows = []
        n_excl = n_ref_missing = 0
        for (ied, ies) in d.pairs:
            fe, fs = d.frames[ied], d.frames[ies]
            t0, t1 = fe["ref"].get(s), fs["ref"].get(s)
            if t0 is None or t1 is None:
                n_ref_missing += 1
                continue
            _, b0 = arm.get(fe["fkey"], s)
            _, b1 = arm.get(fs["fkey"], s)
            if b0 is None or b1 is None:
                n_excl += 1
                continue
            sy = d.spacing_y(fe["pid"], fe["view"])
            rows.append({"pi": fe["pi"], "EF": fe["EF"],
                         "a_t": M.area_change(t0, t1), "a_p": M.area_change(b0, b1),
                         "w_t": M.width_shortening(t0, t1), "w_p": M.width_shortening(b0, b1),
                         "e_t": M.bottom_excursion_mm(t0, t1, fe["H"], sy),
                         "e_p": M.bottom_excursion_mm(b0, b1, fe["H"], sy)})
        res = {"n_pairs_used": len(rows), "n_pairs_excluded_missing_box": n_excl,
               "n_pairs_ref_missing": n_ref_missing}
        if not rows:
            return res
        A = {k: np.array([r[k] for r in rows], float) for k in rows[0]}
        pi = A["pi"].astype(int)
        one = np.ones(len(pi))
        B = self.B

        def mean_of(v):
            return B.boot(B.per_patient(pi, np.stack([v, one], 1)), S.f_mean)

        res["area_change_truth_mean"] = mean_of(A["a_t"])
        res["area_change_model_mean"] = mean_of(A["a_p"])
        res["area_change_ratio_of_means"] = B.boot(
            B.per_patient(pi, np.stack([A["a_p"], A["a_t"]], 1)), S.f_ratio)
        res["area_change_spearman_with_truth"] = B.boot_items_summary(
            pi, S.spearman, [A["a_p"], A["a_t"]])
        res["width_shortening_truth_mean"] = mean_of(A["w_t"])
        res["width_shortening_model_mean"] = mean_of(A["w_p"])
        res["width_shortening_ratio_of_means"] = B.boot(
            B.per_patient(pi, np.stack([A["w_p"], A["w_t"]], 1)), S.f_ratio)
        res["bottom_excursion_mm_truth_mean"] = mean_of(A["e_t"])
        res["bottom_excursion_mm_truth_sd"] = float(np.std(A["e_t"], ddof=1)) \
            if len(pi) > 1 else float("nan")
        res["bottom_excursion_mm_model_mean"] = mean_of(A["e_p"])
        res["bottom_excursion_mm_mae"] = mean_of(np.abs(A["e_p"] - A["e_t"]))
        res["bottom_excursion_pearson_r"] = B.boot(
            B.per_patient(pi, S.pearson_columns(A["e_p"], A["e_t"])), S.f_pearson)
        # patient level: mean over the available views of box-area change vs CAMUS EF
        pts = sorted(set(pi.tolist()))
        pm = np.array([A["a_p"][pi == p].mean() for p in pts])
        tm = np.array([A["a_t"][pi == p].mean() for p in pts])
        ef = np.array([A["EF"][pi == p][0] for p in pts])
        nviews = np.array([(pi == p).sum() for p in pts])
        res["n_patients_ef"] = len(pts)
        res["n_patients_one_view_only"] = int((nviews < 2).sum())
        res["patient_area_change_spearman_with_EF"] = B.boot_items_summary(
            np.array(pts), S.spearman, [pm, ef])
        res["truth_patient_area_change_spearman_with_EF"] = B.boot_items_summary(
            np.array(pts), S.spearman, [tm, ef])
        return res

    # -------------------------------------------------------------- 10: breakdowns
    def breakdowns(self, arm, s):
        it = self.clean_items(arm, s)
        P = self.sys_pairs(arm, s)
        out = {}
        for kind, iv, pv, levels in (
                ("view", it["view"], np.array([VIEWS[v] for v in P["vi"]]), VIEWS),
                ("ImageQuality", it["iq"], P["iq"], ("Good", "Medium", "Poor"))):
            for lev in levels:
                fs, ps = iv == lev, pv == lev
                row = {"n_frames": int(fs.sum()),
                       "mean_iou": float(it["iou"][fs].mean()) if fs.any() else float("nan"),
                       "n_pairs": int(ps.sum())}
                if ps.any():
                    row["r_sys_uncentered"] = M.r_uncentered(P["dp"][ps], P["dt"][ps])
                    row["r_sys_centered"] = M.r_centered(P["dp"][ps], P["dt"][ps], P["vi"][ps])
                out[f"{kind}={lev}"] = row
        return out

    # -------------------------------------------------------------- queries (parse rate)
    def queries(self, arm):
        d = self.d
        st_all, st_clean = [], []
        for s, cond in sorted(arm.covered):
            if s not in self.structs:
                continue
            wc = parse_cond(cond)
            for f in d.frames:
                # only queries actually asked: no query exists for a structure the reference
                # lacks (clean) or for a frame without warp truth (warp)
                if wc is None and f["ref"].get(s) is None:
                    continue
                if wc is not None and (f["fkey"], s, round(wc[1], 2)) not in d.warp_truth:
                    continue
                st, _ = arm.get(f["fkey"], s, cond)
                st_all.append(st)
                if wc is None:
                    st_clean.append(st)
        return {"all": status_counts(st_all), "clean": status_counts(st_clean)}

    # -------------------------------------------------------------- run
    def run(self):
        prior_a = self.arms[PRIOR]
        for name, arm in self.arms.items():
            for s in self.structs:
                if arm.covers(s):
                    self.localization(arm, s, prior_a)
            if name == PRIOR_REF:
                continue
            self.out["queries"][name] = self.queries(arm)
            self.walls(arm, prior_a)
        prior_iou = {s: self.out["localization"][PRIOR][s]["mean_iou"]["est"]
                     for s in self.structs}
        for name, arm in self.arms.items():
            if name == PRIOR_REF:
                continue
            interp = {}
            for s in self.structs:
                if not arm.covers(s):
                    continue
                ok = True if name == PRIOR else M.interpretable(
                    self.out["localization"][name][s]["mean_iou"]["est"], prior_iou[s])
                interp[s] = ok
                self.fig2b(arm, s)
                self.out["responsiveness"].setdefault(name, {})[s] = gate(self.r_sys(arm, s), ok)
                if s in CHAMBERS:
                    for sc in self.d.warp_scales:
                        r = self.r_warp(arm, s, sc)
                        if r is None:
                            continue
                        w = self.out["warp"].setdefault(name, {}).setdefault(s, {})
                        w[wkey(sc)] = gate(r[0], ok)
                        w[f"iou_warped_{wkey(sc)}"] = r[1]
                if s == "lv":
                    self.out["contraction"][name] = gate(self.contraction(arm, s), ok)
                self.out["breakdowns"].setdefault(name, {})[s] = self.breakdowns(arm, s)
            self.out["interpretable"][name] = interp
        return self.out

    # -------------------------------------------------------------- 9: contrasts
    def leave_one_out(self, a, b, s="lv", m="r_sys_centered"):
        """Point estimate of A - B on metric m recomputed once per patient with that patient
        removed (PRESPEC section 3): the statistic is a function of the patients' summed
        sufficient statistics, so removing a patient subtracts its row and the per-view, per-edge
        centering is recomputed on the remaining patients. Gated like the contrast itself."""
        ka, kb = (a, s, m), (b, s, m)
        if ka not in self.suff or kb not in self.suff:
            return None
        ok = all(self.out["interpretable"].get(x, {}).get(s, False) for x in (a, b))
        if not ok:
            return {"interpretable": False}
        vals = []
        for X, f in (self.suff[ka], self.suff[kb]):
            X = np.asarray(X, float)
            rest = X.sum(0)[None] - X                     # n_patients x ...: one patient removed
            with np.errstate(divide="ignore", invalid="ignore"):
                vals.append(np.asarray(f(rest), float))
        d = vals[0] - vals[1]
        pats = self.B.patients
        i_min, i_max = int(np.nanargmin(d)), int(np.nanargmax(d))
        return {"interpretable": True, "struct": s, "metric": m, "n": int(len(d)),
                "min": float(d[i_min]), "min_without": pats[i_min],
                "max": float(d[i_max]), "max_without": pats[i_max],
                "values": {p: float(v) for p, v in zip(pats, d)}}

    def contrast_mean(self, arms_a, b, metrics=SEED_MEAN_METRICS):
        """Mean over arms_a of a statistic minus b's, on the same resamples (each arm's
        statistic, including the per-view centering of R_sys, recomputed in every resample)."""
        res = {}
        for s in self.structs:
            for m in metrics:
                keys = [(x, s, m) for x in arms_a] + [(b, s, m)]
                if any(k not in self.suff for k in keys):
                    continue
                st = [self.B.stat(*self.suff[k]) for k in keys]
                est = float(np.mean([e for e, _ in st[:-1]])) - st[-1][0]
                vals = np.mean([v for _, v in st[:-1]], axis=0) - st[-1][1]
                r = S.summarize(est, vals)
                if m in GATED_METRICS:
                    ok = all(self.out["interpretable"].get(x, {}).get(s, False)
                             for x in list(arms_a) + [b])
                    r = gate(r, ok)
                res.setdefault(s, {})[m] = r
        return res

    def contrast_means(self, arms_a, arms_b, metrics=SEED_MEAN_METRICS):
        """Mean over arms_a minus mean over arms_b of a statistic, on the same resamples (each
        arm's statistic, with its centering, recomputed in every resample)."""
        res = {}
        for s in self.structs:
            for m in metrics:
                ka, kb = [(x, s, m) for x in arms_a], [(x, s, m) for x in arms_b]
                if any(k not in self.suff for k in ka + kb):
                    continue
                sa = [self.B.stat(*self.suff[k]) for k in ka]
                sb = [self.B.stat(*self.suff[k]) for k in kb]
                est = float(np.mean([e for e, _ in sa])) - float(np.mean([e for e, _ in sb]))
                vals = np.mean([v for _, v in sa], axis=0) - np.mean([v for _, v in sb], axis=0)
                r = S.summarize(est, vals)
                if m in GATED_METRICS:
                    ok = all(self.out["interpretable"].get(x, {}).get(s, False)
                             for x in list(arms_a) + list(arms_b))
                    r = gate(r, ok)
                res.setdefault(s, {})[m] = r
        return res

    def contrast(self, a, b, metrics=CONTRAST_METRICS):
        res = {}
        for s in self.structs:
            for m in metrics:
                ka, kb = (a, s, m), (b, s, m)
                if ka not in self.suff or kb not in self.suff:
                    continue
                (XA, fA), (XB, fB) = self.suff[ka], self.suff[kb]
                r = self.B.boot_diff(XA, fA, XB, fB)
                if m in GATED_METRICS:
                    ok = all(self.out["interpretable"].get(x, {}).get(s, False) for x in (a, b))
                    r = gate(r, ok)
                res.setdefault(s, {})[m] = r
        return res


# ====================================================================== completeness
def expected_keys(data, struct, cond):
    """Prediction keys the queries of (struct, cond) produce on this split: one per frame whose
    reference has the structure (clean) or that has warp truth (warp condition)."""
    wc = parse_cond(cond)
    keys = set()
    for f in data.frames:
        if wc is None:
            if f["ref"].get(struct) is not None:
                keys.add((f["fkey"], struct, cond))
        elif (f["fkey"], struct, round(wc[1], 2)) in data.warp_truth:
            keys.add((f["fkey"], struct, cond))
    return keys


def expected_conditions(data, arm, structs, mode="design"):
    """(struct, cond) pairs an arm must cover, from the query design, not from the file: every
    arm answers the clean queries of every queried structure and the warp queries of both
    chambers at every warp scale; the zero-shot arm answers the clean queries and, by the
    zero-shot rule, warp queries only for the chambers it was run on (those its file covers,
    which must then be complete). mode 'covered' (for files of an earlier design, such as the
    pilot): the (struct, cond) pairs the file covers."""
    if mode == "covered":
        return {(s, c) for s, c in arm.covered if s in structs}
    out = {(s, CLEAN) for s in structs if s in CORE_STRUCTS}
    for c in CHAMBERS:
        if c not in structs:
            continue
        for sc in data.warp_scales:
            cond = warp_cond(c, sc)
            if not arm.name.startswith("zeroshot") or (c, cond) in arm.covered:
                out.add((c, cond))
    return out


def missing_rows(data, arm, structs, mode="design"):
    """{'struct/cond': n_missing} over the conditions the arm must cover (absent rows only; a
    row with a non-box status is the model's own miss, not a missing row)."""
    out = {}
    if not arm.preds:
        return {"all": "no rows"}
    for s, cond in sorted(expected_conditions(data, arm, structs, mode)):
        n = len(expected_keys(data, s, cond) - set(arm.preds))
        if n:
            out[f"{s}/{cond}"] = n
    return out


def precondition_L(res, E):
    """Precondition L (PRESPEC section 2): mean IoU, VLM-A (main) minus prior, LV; holds if the
    95% interval is above 0. The LA difference is reported alongside."""
    arm = f"vlm_a_ep{E}"
    L = res["localization"].get(arm)
    if not L or "lv" not in L:
        return {"arm": arm, "holds": None, "reason": "arm not analyzed"}
    d = L["lv"]["mean_iou_minus_prior"]
    out = {"arm": arm, "lv_mean_iou_minus_prior": d, "holds": bool(d["ci"][0] > 0)}
    if "la" in L:
        out["la_mean_iou_minus_prior"] = L["la"]["mean_iou_minus_prior"]
    return out


# ====================================================================== GIF case rule
def gif_case(an, arm_name, s="lv"):
    """PRESPEC 6: among A4C views with ImageQuality Good, the lower-median per-view uncentered
    LV ratio of `arm_name`. Clips whose cfg ED/ES disagree with the ED/ES files are excluded."""
    d = an.d
    arm = an.arms.get(arm_name)
    if arm is None or not arm.covers(s):
        return None
    cands, excluded, nonfinite = [], [], 0
    for (ied, ies) in d.pairs:
        fe, fs = d.frames[ied], d.frames[ies]
        if fe["view"] != "4CH" or fe["IQ"] != "Good":
            continue
        if fe["ref"].get(s) is None or fs["ref"].get(s) is None:
            continue
        _, b0 = arm.get(fe["fkey"], s)
        _, b1 = arm.get(fs["fkey"], s)
        dp, _ = M.pred_delta(b0, b1)
        ratio = M.per_view_ratio(dp, M.delta(fe["ref"][s], fs["ref"][s]))
        if not np.isfinite(ratio):
            nonfinite += 1
            continue
        hs = load_half_sequence(d.root, fe["pid"], "4CH", want_img=False)
        if not hs["lv_area_consistent"]:
            excluded.append(fe["pid"])
            continue
        cands.append((fe["pid"], ratio))
    if not cands:
        return {"arm": arm_name, "n_candidates": 0}
    k = M.lower_median_index([c[1] for c in cands])
    return {"arm": arm_name, "view": "4CH", "pid": cands[k][0], "ratio": cands[k][1],
            "n_candidates": len(cands), "excluded_inconsistent_cfg": excluded,
            "n_nonfinite": nonfinite, "rule": "lower median of per-view uncentered LV ratio, "
            "A4C, ImageQuality Good"}


# ====================================================================== output
def r4(x):
    if x is None:
        return ""
    if isinstance(x, float):
        return "" if not np.isfinite(x) else round(x, 4)
    return x


def est_ci(r):
    """[est, lo, hi] from a bootstrap summary dict (or blanks)."""
    if not r:
        return ["", "", ""]
    return [r4(r["est"]), r4(r["ci"][0]), r4(r["ci"][1])]


def gated_vals(g, key):
    """For a gated result: (values or 'not interpretable', interpretable flag)."""
    if g.get("interpretable"):
        return est_ci(g.get(key)), True
    raw = g["raw_not_interpretable"].get(key)
    return ([NOT_INTERP, "", ""] if raw is not None else ["", "", ""]), False


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def clean_json(o):
    if isinstance(o, dict):
        return {str(k): clean_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean_json(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def write_outputs(out_dir, res):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(clean_json(res), f, indent=1)
    L, CH = res["localization"], res["center_hit"]
    rows = []
    for arm, per in L.items():
        for s, r in per.items():
            ch = CH.get(arm, {}).get(s, {})
            rows.append([arm, s, r["n_frames"], r["n_ref_missing"], r["n_box"], r["n_declined"],
                         r["n_unparseable"], r["n_none"], r["n_missing"], r4(r["rate_box"])]
                        + est_ci(r["mean_iou"]) + est_ci(r.get("mean_iou_minus_prior"))
                        + est_ci(r["recall50"]) + est_ci(r.get("recall50_minus_prior"))
                        + est_ci(r["recall75"]) + est_ci(r.get("recall75_minus_prior"))
                        + est_ci(ch.get("center_hit")) + est_ci(ch.get("center_hit_minus_prior"))
                        + est_ci(ch.get("skill")))
    hdr = ["arm", "struct", "n_frames", "n_ref_missing", "n_box", "n_declined", "n_unparseable",
           "n_none", "n_missing_row", "box_rate"]
    for m in ("mean_iou", "mean_iou_minus_prior", "recall50", "recall50_minus_prior",
              "recall75", "recall75_minus_prior", "center_hit", "center_hit_minus_prior",
              "center_hit_skill"):
        hdr += [m, f"{m}_lo", f"{m}_hi"]
    write_csv(os.path.join(out_dir, "localization.csv"), hdr, rows)

    rows = []
    for arm, per in res["responsiveness"].items():
        for s, g in per.items():
            body = g if g["interpretable"] else g["raw_not_interpretable"]
            for key in [k for k in body if isinstance(body[k], dict) and "est" in body[k]]:
                v, _ = gated_vals(g, key)
                rows.append([arm, s, f"r_sys_{key}"] + v
                            + [body["n_pairs"], body["n_pairs_missing_box_dpred0"]])
    for arm, per in res["warp"].items():
        for s, w in per.items():
            for k, g in w.items():
                if k.startswith("iou_warped"):
                    rows.append([arm, s, k] + est_ci(g) + ["", ""])
                    continue
                body = g if g["interpretable"] else g["raw_not_interpretable"]
                v, _ = gated_vals(g, "ratio_uncentered")
                rows.append([arm, s, f"r_warp_{k}"] + v
                            + [body["n_frames"], body["n_missing_box_dpred0"]])
    write_csv(os.path.join(out_dir, "responsiveness.csv"),
              ["arm", "struct", "measure", "value", "lo", "hi", "n_items",
               "n_missing_box_dpred0"], rows)

    rows = []
    for arm, per in res["fig2b"].items():
        for s, r in per.items():
            for feat in M.FEATURES:
                rows.append([arm, s, feat] + est_ci(r.get(feat))
                            + [r["n_used"], r["n_excluded_missing_box"]])
    write_csv(os.path.join(out_dir, "fig2b.csv"),
              ["arm", "struct", "feature", "pearson_r", "lo", "hi", "n_used",
               "n_excluded_missing_box"], rows)

    rows = []
    for arm, per in res["walls"].items():
        for g, r in per.items():
            for m in ("center_in_myo_mask", "frac_box_on_myo_mask", "iou_segment_box"):
                rows.append([arm, g, m, r["n"]] + est_ci(r[m])
                            + est_ci(r.get(f"{m}_minus_prior")))
    write_csv(os.path.join(out_dir, "walls.csv"),
              ["arm", "group", "metric", "n", "value", "lo", "hi", "minus_prior", "lo", "hi"],
              rows)

    rows = []
    for arm, g in res["contraction"].items():
        body = g if g["interpretable"] else g["raw_not_interpretable"]
        for k, v in body.items():
            if isinstance(v, dict) and "est" in v:
                vals, _ = gated_vals(g, k)
            elif k.endswith("_sd"):
                vals = [r4(v) if g["interpretable"] else NOT_INTERP, "", ""]
            else:
                continue
            rows.append([arm, k] + vals + [body["n_pairs_used"],
                                           body["n_pairs_excluded_missing_box"]])
    write_csv(os.path.join(out_dir, "contraction.csv"),
              ["arm", "measure", "value", "lo", "hi", "n_pairs_used",
               "n_pairs_excluded_missing_box"], rows)

    rows = []
    for cname, per in res["contrasts"].items():
        for s, ms in per.items():
            for m, g in ms.items():
                if g.get("interpretable", True):
                    vals, exc = est_ci(g), g["excludes_0"]
                else:
                    vals, exc = [NOT_INTERP, "", ""], ""
                rows.append([cname, s, m] + vals + [exc])
    write_csv(os.path.join(out_dir, "contrasts.csv"),
              ["contrast", "struct", "metric", "diff", "lo", "hi", "ci_excludes_0"], rows)
    named = res.get("named_contrasts", {})
    if named:
        pl = res.get("precondition_L") or {}
        rows = [["precondition L: VLM-A (main) minus prior", f"{pl.get('arm')}-{PRIOR}", "lv",
                 "mean_iou", "precondition",
                 {True: "holds", False: "does not hold", None: "not evaluable"}[pl.get("holds")]]
                + (est_ci(pl.get("lv_mean_iou_minus_prior"))
                   if pl.get("lv_mean_iou_minus_prior") else ["", "", ""])]
        for lab, c in named.items():
            for s_, m, role in named_metrics(lab):
                cond = "reported only if L holds" if lab.startswith(("P1", "P2")) else ""
                g = res["contrasts"].get(c, {}).get(s_, {}).get(m)
                if g is None:
                    vals = ["not available", "", ""]
                elif g.get("interpretable", True):
                    vals = est_ci(g)
                else:
                    vals = [NOT_INTERP, "", ""]
                rows.append([lab, c, s_, m, role, cond] + vals)
        for lab, lo_ in res.get("leave_one_patient_out", {}).items():
            short = lab.split(":", 1)[0]
            if not lo_.get("interpretable", True):
                rows.append([f"{short} leaving out one patient", lo_["contrast"], "lv",
                             "r_sys_centered", "named secondary (leave one patient out)",
                             "reported only if L holds", NOT_INTERP, "", ""])
                continue
            for k in ("min", "max"):
                rows.append([f"{short} leaving out one patient: {k}imum (without "
                             f"{lo_[k + '_without']})", lo_["contrast"], lo_["struct"],
                             lo_["metric"], "named secondary (leave one patient out)",
                             "reported only if L holds", r4(lo_[k]), "", ""])
        write_csv(os.path.join(out_dir, "named_contrasts.csv"),
                  ["label", "contrast", "struct", "metric", "role", "condition", "est", "lo",
                   "hi"], rows)

    rows = []
    for arm, per in res.get("share_of_prior_to_unet", {}).items():
        for s, ms in per.items():
            if ms.get("interpretable") is False:
                rows.append([arm, s, "all", NOT_INTERP, "", ""])
                continue
            for m, g in ms.items():
                rows.append([arm, s, m] + est_ci(g))
    write_csv(os.path.join(out_dir, "share_of_prior_to_unet.csv"),
              ["arm", "struct", "metric", "share", "lo", "hi"], rows)

    rows = []
    for arm, per in res["breakdowns"].items():
        for s, groups in per.items():
            for gname, r in groups.items():
                ok = res["interpretable"].get(arm, {}).get(s, False)
                rs = [r4(r.get("r_sys_uncentered")), r4(r.get("r_sys_centered"))] if ok else \
                    [NOT_INTERP, NOT_INTERP]
                rows.append([arm, s, gname, r["n_frames"], r4(r["mean_iou"]), r["n_pairs"]] + rs)
    write_csv(os.path.join(out_dir, "breakdowns.csv"),
              ["arm", "struct", "group", "n_frames", "mean_iou", "n_pairs", "r_sys_uncentered",
               "r_sys_centered"], rows)
    write_summary(os.path.join(out_dir, "summary.md"), res)


def _f(r, nd=3):
    if not r or r.get("est") is None or not np.isfinite(r["est"]):
        return "-"
    lo, hi = r["ci"]
    return f"{r['est']:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]"


def _g(g, key, nd=3):
    if g is None:
        return "-"
    if not g["interpretable"]:
        return NOT_INTERP
    return _f(g.get(key), nd)


def write_summary(path, res):
    m = res["meta"]
    lines = [f"# Analysis summary ({m['split']} split)", "",
             f"{m['n_patients']} patients, {m['n_frames']} frames. Patient-level paired cluster "
             f"bootstrap, {m['n_resamples']} resamples, seed {m['seed']}, percentile 95% "
             "intervals. Responsiveness and box-derived contraction read "
             f"\"{NOT_INTERP}\" where the arm's mean IoU does not exceed the prior's.", ""]
    for s in m["structs"]:
        lines += [f"## {s}", "",
                  "| arm | mean IoU | minus prior | R_sys uncentered | R_sys centered | "
                  "R_warp 1.10 |", "|---|---|---|---|---|---|"]
        for arm in m["arms"]:
            L = res["localization"].get(arm, {}).get(s)
            if L is None:
                continue
            R = res["responsiveness"].get(arm, {}).get(s)
            W = res["warp"].get(arm, {}).get(s, {}).get("110")
            lines.append(f"| {arm} | {_f(L['mean_iou'])} | {_f(L.get('mean_iou_minus_prior'))} "
                         f"| {_g(R, 'uncentered')} | {_g(R, 'centered')} "
                         f"| {_g(W, 'ratio_uncentered')} |")
        lines.append("")
    lines += ["## Box-derived contraction (LV)", "",
              "| arm | area change, ratio of means to truth | Spearman with truth | "
              "bottom-edge excursion MAE (mm) |", "|---|---|---|---|"]
    for arm, g in res["contraction"].items():
        lines.append(f"| {arm} | {_g(g, 'area_change_ratio_of_means')} | "
                     f"{_g(g, 'area_change_spearman_with_truth')} | "
                     f"{_g(g, 'bottom_excursion_mm_mae', 2)} |")
    lines.append("")
    if res.get("missing_rows"):
        lines = ["**WARNING: prediction rows missing (analyzed with --allow-missing-rows; missing "
                 "rows score as misses):** " + json.dumps(res["missing_rows"]), ""] + lines
    pl = res.get("precondition_L")
    if pl:
        lines += ["## Precondition L and primary endpoints", ""]
        if pl.get("holds") is None:
            lines += [f"Precondition L: not evaluable ({pl.get('reason')}).", ""]
        else:
            lines += [f"Precondition L ({pl['arm']} minus prior, LV mean IoU): "
                      f"{_f(pl['lv_mean_iou_minus_prior'])} -> "
                      f"{'holds' if pl['holds'] else 'does NOT hold'}."]
            if "la_mean_iou_minus_prior" in pl:
                lines.append(f"LA (reported, not a condition): "
                             f"{_f(pl['la_mean_iou_minus_prior'])}.")
            lines.append("")
            if pl["holds"]:
                for lab in ("P1: U-Net - VLM-A (main)", "P2: detector - VLM-A (main)"):
                    key = res.get("named_contrasts", {}).get(lab)
                    g = res["contrasts"].get(key, {}).get("lv", {}).get("r_sys_centered") \
                        if key else None
                    txt = (_f(g) if g and g.get("interpretable", True) else NOT_INTERP) \
                        if g else "not available"
                    lines.append(f"{lab} (R_sys centered, LV): {txt}")
                for lab, lo_ in res.get("leave_one_patient_out", {}).items():
                    if lo_.get("interpretable", True):
                        lines.append(f"{lab.split(':', 1)[0]} leaving out one patient: "
                                     f"{lo_['min']:.3f} (without {lo_['min_without']}) to "
                                     f"{lo_['max']:.3f} (without {lo_['max_without']})")
                    else:
                        lines.append(f"{lab.split(':', 1)[0]} leaving out one patient: {NOT_INTERP}")
                lines.append("")
            else:
                lines += ["Outcome D: precondition L does not hold; P1 and P2 are not reported "
                          "(PRESPEC section 5).", ""]
    if res["contrasts"]:
        lines += ["## Contrasts (A minus B)", "", "| contrast | struct | metric | difference |",
                  "|---|---|---|---|"]
        for c, per in res["contrasts"].items():
            if c.endswith(f"-{PRIOR}"):
                continue
            for s, ms in per.items():
                for k, g in ms.items():
                    txt = _f(g) if g.get("interpretable", True) else NOT_INTERP
                    lines.append(f"| {c} | {s} | {k} | {txt} |")
        lines.append("")
    if res.get("gif_case"):
        gc = res["gif_case"]
        if gc.get("pid"):
            lines += [f"GIF case rule ({gc['arm']}): {gc['n_candidates']} candidate A4C Good "
                      f"views; selected ratio {gc['ratio']:.3f}.", ""]
    with open(path, "w") as f:
        f.write("\n".join(lines))


# ====================================================================== main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--split", required=True)
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--index", required=True)
    ap.add_argument("--prior", required=True)
    ap.add_argument("--arm", action="append", default=[], metavar="NAME=preds.jsonl")
    ap.add_argument("--warp-truth")
    ap.add_argument("--contrast", action="append", default=[], metavar="X-Y")
    ap.add_argument("--gif-arm", default=None,
                    help="default: VLM-A seed 0 at the main training length")
    ap.add_argument("--main-recipe", default=DEFAULT_MAIN_RECIPE,
                    help="JSON with main_epochs (3 or 6); if absent, 6 is assumed and noted")
    ap.add_argument("--out", required=True)
    ap.add_argument("--expected-rows", choices=("design", "covered"), default="design",
                    help="rows every arm must have: 'design' (default) = this study's query "
                         "design (all structures, all warp conditions; zero-shot warp by its "
                         "rule); 'covered' = the conditions each file covers (files of an "
                         "earlier design, e.g. the pilot); an empty file is refused either way")
    ap.add_argument("--allow-missing-rows", action="store_true",
                    help="analyze arms whose files lack expected rows (missing rows score as "
                         "misses; the counts are printed at the top of summary.md)")
    a = ap.parse_args()
    t0 = time.time()
    data = Data(a.split, a.index, a.root, a.prior, a.warp_truth)

    loaded = {}
    for spec in a.arm:
        name, path = spec.split("=", 1)
        if name in (PRIOR, PRIOR_REF) or name in loaded:
            raise ValueError(f"arm name {name!r} is reserved or repeated")
        preds, info = read_predictions(path)
        loaded[name] = Arm(name, preds, info, source=os.path.basename(path))
    pred_structs = {s for arm in loaded.values() for (s, _) in arm.covered}
    unknown = sorted(pred_structs - set(data.index_structs))
    structs = tuple(s for s in CORE_STRUCTS if s in data.index_structs) + tuple(
        sorted(s for s in pred_structs if s in data.index_structs and s not in CORE_STRUCTS
               and f"2CH/{s}" in data.prior))
    missing = {n: m for n, arm in loaded.items()
               if (m := missing_rows(data, arm, structs, a.expected_rows))}
    if missing and not a.allow_missing_rows:
        raise SystemExit("prediction files lack expected rows (an incomplete file would score "
                         "the absent rows as misses): " + json.dumps(missing)
                         + "\nre-run the inference, or pass --allow-missing-rows deliberately")
    arms = {PRIOR: prior_arm(PRIOR, data.prior, data, structs),
            PRIOR_REF: prior_arm(PRIOR_REF, data.prior_ref, data, structs)}
    arms.update(loaded)
    an = Analysis(data, arms, structs)
    res = an.run()

    main_found = bool(a.main_recipe) and os.path.isfile(a.main_recipe)
    E = int(json.load(open(a.main_recipe))["main_epochs"]) if main_found else 6
    contrasts, named = {}, {}
    for name in loaded:
        contrasts[f"{name}-{PRIOR}"] = an.contrast(name, PRIOR, metrics=("mean_iou",))
    pairs = [(lab, x, y) for lab, x, y in named_contrasts(E)] + [
        (None,) + tuple(c.split("-", 1)) for c in a.contrast]
    for lab, x, y in pairs:
        if x in arms and y in arms:
            if f"{x}-{y}" not in contrasts:
                contrasts[f"{x}-{y}"] = an.contrast(x, y)
            if lab:
                named[lab] = f"{x}-{y}"
    a_main = f"vlm_a_ep{E}"
    for lab, three in SEED_MEANS:
        key = mean_key(three, a_main)
        if all(x in arms for x in three) and a_main in arms:
            contrasts[key] = an.contrast_mean(three, a_main)
        named[lab] = key
    for lab, x in COMPARATOR_SEEDS:      # listed even when the seed is absent ("not available")
        named.setdefault(lab, f"{x}-{a_main}")
    for lab, A_, B_ in vt_seed_means(E):  # likewise always listed
        key = f"{side_key(A_)}-{side_key(B_)}"
        if all(x in arms for x in A_ + B_):
            contrasts[key] = an.contrast_means(A_, B_)
        named[lab] = key
    vt_main = f"vlm_a_vt_ep{E}"          # the vision-tower rows, likewise always listed
    for lab, x, y in (("vision-tower arm - VLM-A (main)", vt_main, a_main),
                      ("U-Net - vision-tower arm (main)", "unet", vt_main),
                      ("detector - vision-tower arm (main)", "detector", vt_main),
                      ("vision-tower arm seed 1 - VLM-A (main)", f"vlm_a_vt_seed1_ep{E}", a_main)):
        named.setdefault(lab, f"{x}-{y}")
    res["contrasts"] = contrasts
    res["named_contrasts"] = named
    # leave-one-patient-out sensitivity of P1 and P2 (descriptive; PRESPEC sections 2 and 3)
    res["leave_one_patient_out"] = {}
    for lab, x in (("P1: U-Net - VLM-A (main)", "unet"), ("P2: detector - VLM-A (main)", "detector")):
        if x in arms and a_main in arms:
            r_ = an.leave_one_out(x, a_main)
            if r_ is not None:
                res["leave_one_patient_out"][lab] = {"contrast": f"{x}-{a_main}", **r_}
    share = share_table(data.boot, an.suff, [x for x in share_arms(E) if x in loaded]) \
        if "unet" in loaded else {}
    # same interpretability rule as responsiveness (SPEC 5.9 / PRESPEC section 3): only where the
    # arm's mean IoU exceeds the prior's for that structure (and the U-Net's does too)
    for arm_name, per in share.items():
        for s_ in list(per):
            ok = (res["interpretable"].get(arm_name, {}).get(s_, False)
                  and res["interpretable"].get("unet", {}).get(s_, False))
            if not ok:
                per[s_] = {"interpretable": False}
    res["share_of_prior_to_unet"] = share
    res["precondition_L"] = precondition_L(res, E)
    res["missing_rows"] = missing
    gif_arm = a.gif_arm or f"vlm_a_ep{E}"
    res["gif_case"] = None
    res["meta"] = {
        "split": a.split, "n_patients": data.boot.n, "n_frames": len(data.frames),
        "n_patient_views": len(data.pairs), "n_resamples": data.boot.n_resamples,
        "seed": data.boot.seed, "ci": "percentile 95%", "structs": list(structs),
        "arms": list(arms), "arm_sources": {k: v.source for k, v in arms.items()},
        "reader_info": {k: v.info for k, v in loaded.items()},
        "unknown_structs_skipped": unknown, "warp_scales": data.warp_scales,
        "prior": "per view x structure median of normalized training boxes (ED+ES pooled)",
        "prior_ref": "same construction fitted on the evaluated frames; reference only",
        "main_epochs": E, "main_recipe_file_found": main_found,
        "share_of_prior_to_unet": "descriptive: mean IoU (arm - prior) / (U-Net - prior); "
                                  "responsiveness arm / U-Net (prior = 0); paired patient "
                                  "bootstrap",
        "runtime_s": None}
    if a.expected_rows != "design":
        res["meta"]["expected_rows"] = f"{a.expected_rows} (rows of an earlier query design)"
    res["meta"]["runtime_s"] = round(time.time() - t0, 1)
    write_outputs(a.out, res)
    # display-only GIF case: computed after the outputs are written, a failure is reported
    try:
        res["gif_case"] = gif_case(an, gif_arm)
    except Exception as e:  # noqa: BLE001
        res["gif_case"] = {"arm": gif_arm, "error": f"{type(e).__name__}: {e}"}
        print(f"GIF case rule failed (outputs kept): {res['gif_case']['error']}")
    write_outputs(a.out, res)
    if missing:
        print("WARNING: missing prediction rows (analyzed with --allow-missing-rows): "
              + json.dumps(missing))
    print(f"analysis of {len(arms)} arms on {len(data.frames)} {a.split} frames "
          f"-> {a.out} ({res['meta']['runtime_s']} s)")


if __name__ == "__main__":
    main()
