"""Mid-wall segment boxes built from the CAMUS myocardium label by geometry.

Construction (per frame, original pixel grid; points are (x, y) = (col, row) indices):
1. Base midpoint B: centroid of the LV-cavity pixels within k px (Chebyshev, i.e. a
   (2k+1)x(2k+1) square dilation of the LA) of an LA pixel, k = 1..5, first non-empty k.
   Fallbacks (counted): 'nearest_la' = centroid of the LV pixels within 2 px of the minimum
   Euclidean distance to the LA; 'basal_rows' (no LA label) = centroid of the 3 lowest LV rows.
2. Apex A: LV-cavity pixel farthest from B (first in raster order on ties).
3. For each myocardium pixel p: t = (p - A).(B - A) / |B - A|^2; keep t in [t_lo, t_hi)
   (mid third: [1/3, 2/3)).
4. Split by the side of the axis A->B: the side whose normal points to smaller x is image-left
   ('wall_l'), the other image-right ('wall_r'). Pixels exactly on the axis are dropped.
5. Per side keep the largest 8-connected component (counted when there were several) and take
   its tight box. A segment exists if the kept component has >= MIN_SEGMENT_PX pixels.
"""
import numpy as np
from scipy import ndimage as ndi

from .boxes import tight_box

MIN_SEGMENT_PX = 50
BASE_K_MAX = 5
SIDES = ("wall_l", "wall_r")

# Image side -> structure key.
# A4C: determined from the data (scripts/check_orientation.py -> results/orientation_check.json
# and visual checks): the right ventricle lies on image-LEFT of the LV, so the interventricular
# septum is the image-left wall and the LV lateral wall the image-right wall.
# A2C: ASSUMPTION, not checked from the data (this view has no right-heart landmark). We assume
# the standard display relation of the apical views: with the septum on image-left in A4C, the
# inferior wall is image-left and the anterior wall image-right in A2C.
SIDE_TO_STRUCT = {
    "4CH": {"wall_l": "septum", "wall_r": "lateral"},
    "2CH": {"wall_l": "inferior", "wall_r": "anterior"},
}


def _centroid(sel):
    ys, xs = np.nonzero(sel)
    return np.array([xs.mean(), ys.mean()], dtype=float)


def base_point(lv, la, k_max=BASE_K_MAX):
    """Return (B, k, fallback). B is (x, y); k is the dilation radius used or None."""
    for k in range(1, k_max + 1):
        touch = lv & ndi.binary_dilation(la, structure=np.ones((2 * k + 1, 2 * k + 1), bool))
        if touch.any():
            return _centroid(touch), k, None
    if la.any():
        dist = ndi.distance_transform_edt(~la)
        dmin = dist[lv].min()
        return _centroid(lv & (dist <= dmin + 2)), None, "nearest_la"
    ys, _ = np.nonzero(lv)
    return _centroid(lv & (np.arange(lv.shape[0])[:, None] >= ys.max() - 2)), None, "basal_rows"


def apex_point(lv, B):
    ys, xs = np.nonzero(lv)
    d2 = (xs - B[0]) ** 2 + (ys - B[1]) ** 2
    i = int(np.argmax(d2))
    return np.array([xs[i], ys[i]], dtype=float)


def left_normal(A, B):
    """Unit normal of the axis A->B that points toward smaller x (image-left)."""
    d = B - A
    n = np.array([-d[1], d[0]], dtype=float)
    if n[0] > 0 or (n[0] == 0 and n[1] > 0):
        n = -n
    return n / (np.linalg.norm(n) + 1e-12)


def axis_coords(shape, A, B):
    """Per-pixel (t, s): t along A->B normalized to [0, 1] at A..B; s = signed distance (px) to
    the axis, positive on the image-left side."""
    H, W = shape
    yy, xx = np.mgrid[0:H, 0:W].astype(float)
    d = B - A
    L2 = float(d @ d)
    px, py = xx - A[0], yy - A[1]
    t = (px * d[0] + py * d[1]) / L2
    n = left_normal(A, B)
    s = px * n[0] + py * n[1]
    return t, s


def _largest_cc(sel):
    lab, n = ndi.label(sel, structure=np.ones((3, 3), bool))
    if n <= 1:
        return sel, n
    sizes = np.bincount(lab.ravel())[1:]
    return lab == (int(np.argmax(sizes)) + 1), n


def wall_segments(msk, t_lo=1 / 3, t_hi=2 / 3, min_px=MIN_SEGMENT_PX, return_masks=False):
    """Build the two wall segment boxes of one frame.

    Returns a dict:
      A, B: [x, y] apex / base midpoint (pixel indices), base_k, base_fallback,
      wall_l / wall_r: {box, n_px, n_px_raw, n_components, multi_component, exists}
      masks (only if return_masks): {'wall_l': bool array, 'wall_r': bool array}
    Use t_hi=np.inf for the information-only 'whole half-wall' (basal + mid) variant.
    """
    lv, myo, la = msk == 1, msk == 2, msk == 3
    out = {"A": None, "B": None, "base_k": None, "base_fallback": None}
    empty = {"box": None, "n_px": 0, "n_px_raw": 0, "n_components": 0,
             "multi_component": False, "exists": False}
    if not lv.any() or not myo.any():
        out["base_fallback"] = "no_lv_or_myo"
        for sd in SIDES:
            out[sd] = dict(empty)
        if return_masks:
            out["masks"] = {sd: np.zeros_like(lv) for sd in SIDES}
        return out
    B, k, fb = base_point(lv, la)
    A = apex_point(lv, B)
    out.update(A=[float(A[0]), float(A[1])], B=[float(B[0]), float(B[1])], base_k=k,
               base_fallback=fb)
    t, s = axis_coords(msk.shape, A, B)
    band = myo & (t >= t_lo) & (t < t_hi)
    masks = {}
    for sd, side_sel in (("wall_l", s > 0), ("wall_r", s < 0)):
        raw = band & side_sel
        kept, ncc = _largest_cc(raw) if raw.any() else (raw, 0)
        n = int(kept.sum())
        out[sd] = {"box": tight_box(kept), "n_px": n, "n_px_raw": int(raw.sum()),
                   "n_components": int(ncc), "multi_component": bool(ncc > 1),
                   "exists": bool(n >= min_px)}
        masks[sd] = kept
    if return_masks:
        out["masks"] = masks
    return out


def wall_struct(view, side):
    """Structure key ('septum', 'lateral', 'anterior', 'inferior') for an image side."""
    return SIDE_TO_STRUCT[view][side]
