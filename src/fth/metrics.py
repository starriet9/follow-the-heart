"""Metric definitions (SPEC section 5). Boxes are normalized [x1, y1, x2, y2] unless noted.

Edge order everywhere: x1 = image-left, y1 = top (apex side), x2 = image-right,
y2 = bottom (base side).

Responsiveness (R) is a pooled slope through the origin:
    R = sum(dpred * dtrue) / sum(dtrue^2) over edges and items.
Centered R first subtracts, from dpred and from dtrue separately, their own mean per group
(view) and edge. For the bootstrap the per-patient sufficient statistics per (view, edge) group
are [n, sum dpred, sum dtrue, sum dpred*dtrue, sum dtrue^2]; centering then reduces to
    sum(pt) - sum(p) sum(t) / n   and   sum(tt) - sum(t)^2 / n   per group,
so the centering is recomputed in every resample.
"""
import numpy as np

from .boxes import box_center, center_in_box, center_in_mask_and_fraction, denorm_box, iou

EDGES = ("x1", "y1", "x2", "y2")
EDGE_NAMES = {"x1": "left", "y1": "top_apex", "x2": "right", "y2": "bottom_base"}
FEATURES = ("cx", "cy", "w", "h")


# ------------------------------------------------------------------ per-frame scores
def frame_iou(pred, ref):
    """IoU; a missing prediction scores 0."""
    return iou(pred, ref)


def center_hit(pred, ref):
    """1.0 if the predicted box center lies inside the reference box, else 0.0 (miss = 0)."""
    return float(center_in_box(pred, ref))


def wall_scores(pred_norm, mask_bool):
    """EchoLens-style wall scoring against an expert mask: (center_in_mask, frac_on_mask).

    The normalized box is mapped to the pixel grid of the mask; a missing box scores (0, 0).
    """
    H, W = mask_bool.shape
    return center_in_mask_and_fraction(denorm_box(pred_norm, W, H), mask_bool)


def box_features(b):
    """(cx, cy, w, h) of a box."""
    cx, cy = box_center(b)
    return np.array([cx, cy, b[2] - b[0], b[3] - b[1]], dtype=float)


def skill(obs, prior):
    """(observed - prior) / (1 - prior)."""
    return (obs - prior) / (1.0 - prior)


def interpretable(arm_mean_iou, prior_mean_iou):
    """SPEC 5.8: responsiveness and contraction are interpretable only if the arm's mean IoU
    (point estimate) exceeds the prior's."""
    return bool(arm_mean_iou > prior_mean_iou)


# ------------------------------------------------------------------ deltas
def delta(b0, b1):
    """Edge change b1 - b0 (4,), or None if either box is missing."""
    if b0 is None or b1 is None:
        return None
    return np.asarray(b1, dtype=float) - np.asarray(b0, dtype=float)


def pred_delta(b0, b1):
    """Predicted change with the missing-box rule: Δpred = 0 if either box is missing.

    Returns (delta (4,), missing: bool).
    """
    d = delta(b0, b1)
    return (np.zeros(4), True) if d is None else (d, False)


# ------------------------------------------------------------------ responsiveness
def r_uncentered(dpred, dtrue):
    """Pooled slope sum(dp*dt) / sum(dt^2) over all items and edges (arrays n x 4)."""
    dp, dt = np.asarray(dpred, float), np.asarray(dtrue, float)
    den = (dt * dt).sum()
    return float((dp * dt).sum() / den) if den > 0 else float("nan")


def r_centered(dpred, dtrue, groups):
    """Centered slope: dpred and dtrue each centered by their own per-group, per-edge mean."""
    dp, dt = np.array(dpred, float), np.array(dtrue, float)
    groups = np.asarray(groups)
    for g in np.unique(groups):
        sel = groups == g
        dp[sel] -= dp[sel].mean(0)
        dt[sel] -= dt[sel].mean(0)
    den = (dt * dt).sum()
    return float((dp * dt).sum() / den) if den > 0 else float("nan")


def r_columns(dpred, dtrue):
    """Per-item, per-edge sufficient statistics (n x 4 x 5): [1, p, t, p*t, t*t]."""
    dp, dt = np.asarray(dpred, float), np.asarray(dtrue, float)
    return np.stack([np.ones_like(dp), dp, dt, dp * dt, dt * dt], axis=-1)


def _num_den(s, centered):
    """s: (..., G, 5) summed statistics per group. Returns (num, den) summed over groups."""
    n, sp, st, spt, stt = (s[..., i] for i in range(5))
    if centered:
        with np.errstate(divide="ignore", invalid="ignore"):
            num = np.where(n > 0, spt - sp * st / np.where(n > 0, n, 1), 0.0)
            den = np.where(n > 0, stt - st * st / np.where(n > 0, n, 1), 0.0)
    else:
        num, den = spt, stt
    return num.sum(-1), den.sum(-1)


def make_f_r(centered, group_mask=None):
    """Vectorized R over summed group statistics of shape (..., G, 5).

    group_mask (G,) bool selects the groups that enter (e.g. one edge for per-edge values).
    """
    def f(s):
        if group_mask is not None:
            s = s[..., np.asarray(group_mask, bool), :]
        num, den = _num_den(s, centered)
        with np.errstate(divide="ignore", invalid="ignore"):
            return num / den
    return f


def per_view_ratio(dpred, dtrue):
    """Ratio for one patient-view: sum over edges dp*dt / sum over edges dt^2 (GIF case rule)."""
    return r_uncentered(np.asarray(dpred, float)[None], np.asarray(dtrue, float)[None])


def lower_median_index(values):
    """Index of the median value; with an even count, the lower of the two middle values.

    Ties are broken by original order (stable sort).
    """
    v = np.asarray(values, float)
    if len(v) == 0:
        raise ValueError("no values")
    order = np.argsort(v, kind="stable")
    return int(order[(len(v) - 1) // 2])


# ------------------------------------------------------------------ box-derived contraction
def area_change(b_ed, b_es):
    """Box-area change 1 - area(ES) / area(ED) (scale-free, so normalized boxes are fine)."""
    a0 = (b_ed[2] - b_ed[0]) * (b_ed[3] - b_ed[1])
    a1 = (b_es[2] - b_es[0]) * (b_es[3] - b_es[1])
    return 1.0 - a1 / a0


def width_shortening(b_ed, b_es):
    """Box-width shortening 1 - width(ES) / width(ED)."""
    return 1.0 - (b_es[2] - b_es[0]) / (b_ed[2] - b_ed[0])


def bottom_excursion_mm(b_ed, b_es, H, spacing_y_mm):
    """Bottom-edge (base-side) excursion (y2_ED - y2_ES) * H * spacing, in mm ("MAPSE-like")."""
    return (b_ed[3] - b_es[3]) * H * spacing_y_mm
