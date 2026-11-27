"""Share of the distance from the image-blind prior to the U-Net that an arm has covered.

  mean IoU:          (arm - prior) / (U-Net - prior)
  responsiveness:    arm / U-Net            (the prior's responsiveness is 0 by construction)

Descriptive only. Point estimate from the full sums; the 95% interval from the same patient
resamples for the three quantities (paired), percentile, over finite resamples.
"""
import numpy as np

from .stats import summarize


def share_iou(boot, arm, prior, unet):
    """arm, prior, unet: (X, f) sufficient statistics of the same frames (mean IoU)."""
    (ea, va), (ep, vp), (eu, vu) = ((np.float64(e), v) for e, v in (
        boot.stat(X, f) for X, f in (arm, prior, unet)))
    with np.errstate(divide="ignore", invalid="ignore"):
        return summarize((ea - ep) / (eu - ep), (va - vp) / (vu - vp))


def share_ratio(boot, arm, unet):
    """arm / U-Net for a responsiveness measure (prior = 0)."""
    (ea, va), (eu, vu) = ((np.float64(e), v) for e, v in (boot.stat(X, f) for X, f in (arm, unet)))
    with np.errstate(divide="ignore", invalid="ignore"):
        return summarize(ea / eu, va / vu)


def share_table(boot, suff, arms, unet="unet", prior="prior", structs=("lv", "la"),
                resp_metrics=("r_sys_centered", "r_sys_uncentered", "r_warp_110")):
    """{arm: {struct: {metric: summary}}} from a dict suff[(arm, struct, metric)] = (X, f).
    Missing inputs are skipped."""
    out = {}
    for a in arms:
        for s in structs:
            row = {}
            k = (a, s, "mean_iou")
            if all(x in suff for x in (k, (prior, s, "mean_iou"), (unet, s, "mean_iou"))):
                row["mean_iou"] = share_iou(boot, suff[k], suff[(prior, s, "mean_iou")],
                                            suff[(unet, s, "mean_iou")])
            for m in resp_metrics:
                if (a, s, m) in suff and (unet, s, m) in suff:
                    row[m] = share_ratio(boot, suff[(a, s, m)], suff[(unet, s, m)])
            if row:
                out.setdefault(a, {})[s] = row
    return out
