"""Pooled out-of-fold analysis of the cross-validation over the training patients (fth.folds).

Per arm and chamber (LV, LA), on the held-out clean ED/ES frames of all folds pooled:
- mean IoU and its difference from the image-blind prior of the frame's own fold;
- R_sys uncentered and centered (SPEC 5.5), where the centering groups are fold x view x edge and
  the numerator and denominator are summed over the groups (so over folds);
- paired contrasts and the share of the prior-to-U-Net distance (fth.share).
Intervals: patient bootstrap stratified by fold (fth.folds.StratifiedBootstrap), centering
recomputed inside every resample from the summed per-group statistics. The trained fold models
are treated as fixed: the interval reflects patient sampling only, not training variation.
"""
import numpy as np

from . import PHASES, VIEWS
from . import metrics as M
from . import stats as S
from .boxes import norm_box
from .share import share_table


def _gate(result, ok):
    return {"interpretable": True, **result} if ok else {"interpretable": False,
                                                         "raw_not_interpretable": result}

CHAMBERS = ("lv", "la")


def completeness(index, fold_of, priors, arms, n_folds, structs=CHAMBERS):
    """Per fold: whether the prior is present and, per arm, the expected clean (frame, chamber)
    rows of the held-out patients (frames whose reference has the chamber), how many are present
    and how many are missing. Row counts only, no performance numbers."""
    rec = {(r["pid"], r["view"], r["phase"]): r for r in index}
    out = {}
    for k in range(n_folds):
        pids = [p for p, f in fold_of.items() if f == k]
        exp = [(f"{p}_{v}_{ph}", s, "clean") for p in pids for v in VIEWS for ph in PHASES
               for s in structs if rec[(p, v, ph)]["box_px"].get(s) is not None]
        row = {"patients": len(pids), "prior": k in priors, "expected_rows": len(exp)}
        for a, preds in arms.items():
            have = [e for e in exp if e in preds]
            fold_keys = {x for x in preds if fold_of.get(x[0].rsplit("_", 2)[0]) == k}
            row[a] = {"file": bool(fold_keys), "rows_present": len(have),
                      "rows_missing": len(exp) - len(have)}
        out[f"fold{k}"] = row
    return out


def incomplete(comp, arm_names):
    """List of problems that make the cross-validation incomplete (empty if complete)."""
    probs = []
    for fold, row in comp.items():
        if not row["prior"]:
            probs.append(f"{fold}: prior missing")
        for a in arm_names:
            r = row.get(a)
            if r is None or not r["file"]:
                probs.append(f"{fold}: {a} predictions missing")
            elif r["rows_missing"]:
                probs.append(f"{fold}: {a} lacks {r['rows_missing']} of {row['expected_rows']} "
                             "expected rows")
    return probs


def r_sys_X(boot, pi, gi, dp, dt, n_groups):
    """Per-patient sufficient statistics (n_patients x n_groups*4 x 5) of ED->ES pairs.

    pi: patient index per pair; gi: group per pair (e.g. fold * n_views + view); dp, dt: n x 4."""
    cols = M.r_columns(dp, dt)                                   # n x 4 x 5
    full = np.zeros((len(pi), n_groups, 4, 5))
    full[np.arange(len(pi)), np.asarray(gi, int)] = cols
    return boot.per_patient(np.asarray(pi, int), full.reshape(len(pi), -1, 5))


class CV:
    def __init__(self, index, fold_of, priors, arms, boot_cls=None, n_resamples=S.N_RESAMPLES):
        """index: frame records of the training split (box_px, W, H, pid, view, phase);
        fold_of: {pid: fold}; priors: {fold: prior dict 'view/struct' -> normalized box};
        arms: {name: preds dict (frame_key, struct, cond) -> {'status', 'box'}}.
        Patients: those of the folds covered by every arm, in fold_of order."""
        from .folds import StratifiedBootstrap
        self.folds = sorted(f for f in set(fold_of.values()) if f in priors and all(
            any(fold_of.get(k[0].rsplit("_", 2)[0]) == f for k in p) for p in arms.values()))
        self.fidx = {f: i for i, f in enumerate(self.folds)}
        self.patients = [p for p in fold_of if fold_of[p] in self.fidx]
        strata = [fold_of[p] for p in self.patients]
        cls = boot_cls or StratifiedBootstrap
        self.B = cls(self.patients, strata, n_resamples=n_resamples)
        self.fold_of, self.priors = fold_of, priors
        rec = {(r["pid"], r["view"], r["phase"]): r for r in index}
        self.frames = []
        for p in self.patients:
            for v in VIEWS:
                for ph in PHASES:
                    r = rec[(p, v, ph)]
                    self.frames.append({"pid": p, "pi": self.B.pindex[p], "view": v, "phase": ph,
                                        "fold": fold_of[p], "fkey": f"{p}_{v}_{ph}",
                                        "ref": {s: norm_box(r["box_px"][s], r["W"], r["H"])
                                                for s in CHAMBERS}})
        self.arms = dict(arms)
        self.arms["prior"] = {(f["fkey"], s, "clean"): {
            "status": "box", "box": list(priors[f["fold"]][f"{f['view']}/{s}"])}
            for f in self.frames for s in CHAMBERS}
        self.suff = {}

    def get(self, arm, fkey, s):
        p = self.arms[arm].get((fkey, s, "clean"))
        return None if p is None or p["status"] != "box" else p["box"]

    # ---------------------------------------------------------------- per-arm statistics
    def mean_iou_X(self, arm, s, fold=None):
        rows, pi = [], []
        for f in self.frames:
            if f["ref"][s] is None or (fold is not None and f["fold"] != fold):
                continue
            rows.append([M.frame_iou(self.get(arm, f["fkey"], s), f["ref"][s]), 1.0])
            pi.append(f["pi"])
        return self.B.per_patient(pi, np.array(rows))

    def pairs(self, arm, s, fold=None):
        by = {f["fkey"]: f for f in self.frames}
        pi, gi, dp, dt, miss = [], [], [], [], 0
        for p in self.patients:
            if fold is not None and self.fold_of[p] != fold:
                continue
            for vi, v in enumerate(VIEWS):
                fe, fs = by[f"{p}_{v}_ED"], by[f"{p}_{v}_ES"]
                if fe["ref"][s] is None or fs["ref"][s] is None:
                    continue
                d, m = M.pred_delta(self.get(arm, fe["fkey"], s), self.get(arm, fs["fkey"], s))
                miss += m
                pi.append(fe["pi"])
                gi.append(self.fidx[fe["fold"]] * len(VIEWS) + vi)
                dp.append(d)
                dt.append(M.delta(fe["ref"][s], fs["ref"][s]))
        return (np.array(pi, int), np.array(gi, int), np.array(dp).reshape(-1, 4),
                np.array(dt).reshape(-1, 4), miss)

    def r_X(self, arm, s, fold=None):
        pi, gi, dp, dt, miss = self.pairs(arm, s, fold)
        return r_sys_X(self.B, pi, gi, dp, dt, len(self.folds) * len(VIEWS)), len(pi), miss

    # ---------------------------------------------------------------- analysis
    def run(self, arm_names, contrasts, share_arms, unet="unet"):
        out = {"arms": {}, "contrasts": {}, "per_fold": {}, "share_of_prior_to_unet": {},
               "interpretable": {}}
        for a in ["prior"] + list(arm_names):
            for s in CHAMBERS:
                X = self.mean_iou_X(a, s)
                self.suff[(a, s, "mean_iou")] = (X, S.f_mean)
                res = {"mean_iou": self.B.boot(X, S.f_mean)}
                if a != "prior":
                    Xp = self.suff[("prior", s, "mean_iou")][0]
                    res["mean_iou_minus_own_fold_prior"] = self.B.boot_diff(X, S.f_mean, Xp,
                                                                            S.f_mean)
                    Xr, n, miss = self.r_X(a, s)
                    res["n_pairs"], res["n_pairs_missing_box_dpred0"] = n, miss
                    # the interpretability rule of SPEC 5.9 / PRESPEC section 3 (fth.metrics),
                    # applied to the pooled cross-validation mean IoU
                    ok = M.interpretable(res["mean_iou"]["est"],
                                         out["arms"]["prior"][s]["mean_iou"]["est"])
                    out["interpretable"].setdefault(a, {})[s] = ok
                    for centered, lab in ((False, "uncentered"), (True, "centered")):
                        f = M.make_f_r(centered)
                        res[f"r_sys_{lab}"] = _gate(self.B.boot(Xr, f), ok)
                        self.suff[(a, s, f"r_sys_{lab}")] = (Xr, f)
                out["arms"].setdefault(a, {})[s] = res
        for name, (x, y) in contrasts.items():
            r = {}
            for s in CHAMBERS:
                for m in ("mean_iou", "r_sys_uncentered", "r_sys_centered"):
                    if (x, s, m) in self.suff and (y, s, m) in self.suff:
                        (XA, fA), (XB, fB) = self.suff[(x, s, m)], self.suff[(y, s, m)]
                        d = self.B.boot_diff(XA, fA, XB, fB)
                        if m.startswith("r_sys"):
                            d = _gate(d, all(out["interpretable"].get(z, {}).get(s, False)
                                             for z in (x, y)))
                        r.setdefault(s, {})[m] = d
            if r:
                out["contrasts"][name] = {"a": x, "b": y, **r}
        for fold in self.folds:
            row = {}
            for a in arm_names:
                for s in CHAMBERS:
                    X = self.mean_iou_X(a, s, fold)
                    Xp = self.mean_iou_X("prior", s, fold)
                    Xr, _, _ = self.r_X(a, s, fold)
                    ps = lambda Z, f: float(f(Z.sum(0)[None])[0])  # noqa: E731
                    with np.errstate(divide="ignore", invalid="ignore"):
                        row.setdefault(a, {})[s] = {
                            "mean_iou": ps(X, S.f_mean),
                            "mean_iou_minus_prior": ps(X, S.f_mean) - ps(Xp, S.f_mean),
                            "r_sys_uncentered": ps(Xr, M.make_f_r(False)),
                            "r_sys_centered": ps(Xr, M.make_f_r(True))}
            out["per_fold"][f"fold{fold}"] = row
        share = share_table(
            self.B, self.suff, [a for a in share_arms if a in arm_names], unet=unet,
            resp_metrics=("r_sys_centered", "r_sys_uncentered"))
        for a, per in share.items():
            for s in list(per):
                if not (out["interpretable"].get(a, {}).get(s, False)
                        and out["interpretable"].get(unet, {}).get(s, False)):
                    per[s] = {"interpretable": False}
        out["share_of_prior_to_unet"] = share
        out["meta"] = {"folds": self.folds, "n_patients": len(self.patients),
                       "n_resamples": self.B.n_resamples, "seed": self.B.seed,
                       "bootstrap": "patients resampled within each fold (stratified), paired "
                                    "across arms; centering per fold x view x edge recomputed in "
                                    "every resample",
                       "note": "The interval treats the trained fold models as fixed: it reflects "
                               "patient sampling only, not model-training variation."}
        return out
