"""Image-blind prior: per-structure, per-view median normalized box.

Fit on a list of frame records (ED and ES pooled; the caller passes training frames only).
Each record needs 'view', 'W', 'H' and 'box_px' {struct: [x1, y1, x2, y2] | None}.
The median is taken per coordinate independently. Keys are '<view>/<struct>'.
"""
import numpy as np

from .boxes import denorm_box, norm_box


def fit_prior(records, structs, views=("2CH", "4CH")):
    """Return ({'<view>/<struct>': [x1, y1, x2, y2] normalized}, {'<view>/<struct>': n_used})."""
    prior, n_used = {}, {}
    for v in views:
        for s in structs:
            nb = [norm_box(r["box_px"][s], r["W"], r["H"]) for r in records
                  if r["view"] == v and r["box_px"].get(s) is not None]
            if not nb:
                raise ValueError(f"no boxes for {v}/{s}")
            prior[f"{v}/{s}"] = [float(x) for x in np.median(np.array(nb), axis=0)]
            n_used[f"{v}/{s}"] = len(nb)
    return prior, n_used


def apply_prior(prior, view, struct, W, H):
    """Prior box in pixel coordinates of a W x H frame."""
    return denorm_box(prior[f"{view}/{struct}"], W, H)
