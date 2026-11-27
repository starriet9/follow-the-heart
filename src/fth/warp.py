"""Controlled 2D warp that scales one structure about its centroid (e.g. +10% or -10%).

This is a synthetic, controlled deformation used to test responsiveness; it is not an
anatomical change.
"""
import math

import numpy as np

from .boxes import scale_box_about, tight_box


def _smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def radial_profile(scale, outer=2.0, n=20001, r_max=None):
    """Forward radial map f(r) = r * g(r) on a grid; returns (r, f).

    g = scale for r <= 1, decays smoothly (smoothstep) to 1 between r = 1 and r = outer, and is
    1 beyond. f is strictly increasing for 0.5 < scale < 1.5 with outer = 2 (checked by
    chamber_warp), so the map is invertible.
    """
    if r_max is None:
        r_max = outer * 1.5 + 2
    r = np.linspace(0, r_max, n)
    g = np.where(r <= 1, scale, np.where(r >= outer, 1.0,
                 1 + (scale - 1) * (1 - _smoothstep((r - 1) / (outer - 1)))))
    return r, r * g


def chamber_warp(img, msk, label, scale=1.10, outer=2.0, margin=1.05, keep_sector=True):
    """Smooth local warp that scales structure `label` linearly by `scale` about its centroid.

    Inside an ellipse centered on the mask centroid that contains the structure's tight box
    (semi-axes = max half-extent * sqrt(2) * margin), the map is a pure scaling by `scale`;
    between normalized radius 1 and `outer` the scale returns smoothly to 1; beyond `outer` the
    map is the identity. Works for enlargement (scale > 1) and shrinkage (scale < 1).
    Image: bilinear; mask: nearest. Returns (img_w or None, msk_w, info).

    keep_sector=True (default): after warping, image pixels outside the ultrasound sector of the
    ORIGINAL image (sector.sector_mask(img)) take the ORIGINAL image's values, so the fan outline is
    unchanged and the warped and clean images are identical outside the fan (a larger chamber seen
    through the same window). The mask is not altered: the reference box of the warped chamber
    comes from the full warped mask, as reference boxes of unwarped frames come from expert masks
    that may extend past the fan. Limitation: with scale < 1 the black background pulled inside
    the fan stays black (it cannot be filled). info then also holds 'n_restored' (pixels outside
    the sector whose warped value differed from the original and was restored) and
    'n_outside_sector'.
    keep_sector=False reproduces the earlier behavior exactly (fan edge displaced with the warp).
    """
    from scipy.ndimage import map_coordinates
    H, W = msk.shape
    sel = msk == label
    ys, xs = np.nonzero(sel)
    if len(xs) == 0:
        raise ValueError(f"label {label} absent")
    cx, cy = xs.mean() + 0.5, ys.mean() + 0.5  # continuous centroid
    b = tight_box(sel)
    a = max(cx - b[0], b[2] - cx) * math.sqrt(2) * margin
    c = max(cy - b[1], b[3] - cy) * math.sqrt(2) * margin
    r, f = radial_profile(scale, outer)
    if not np.all(np.diff(f) > 0):
        raise AssertionError(f"warp not monotone for scale={scale}, outer={outer}")
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    u, v = (xx + 0.5 - cx) / a, (yy + 0.5 - cy) / c
    r_out = np.sqrt(u * u + v * v)
    # inverse map; beyond the grid the map is the identity (f == r there). np.interp would
    # clamp to the last grid value, so handle that range explicitly.
    r_in = np.where(r_out < f[-1], np.interp(r_out, f, r), r_out)
    fac = np.where(r_out > 1e-9, r_in / np.maximum(r_out, 1e-9), 1.0 / scale)
    src_x = cx + (xx + 0.5 - cx) * fac - 0.5
    src_y = cy + (yy + 0.5 - cy) * fac - 0.5
    img_w = None
    if img is not None:
        img_w = map_coordinates(img.astype(np.float32), [src_y, src_x], order=1,
                                mode="constant", cval=0.0)
        img_w = np.clip(np.rint(img_w), 0, 255).astype(np.uint8)
    msk_w = map_coordinates(msk, [src_y, src_x], order=0, mode="constant",
                            cval=0).astype(np.uint8)
    info = {"centroid": [float(cx), float(cy)], "semi_axes": [float(a), float(c)],
            "scale": float(scale), "outer": float(outer)}
    if img is not None and keep_sector:
        from .sector import sector_mask
        outside = ~sector_mask(img)
        info["n_restored"] = int(np.count_nonzero(img_w[outside] != img[outside]))
        info["n_outside_sector"] = int(outside.sum())
        img_w[outside] = img[outside]
    return img_w, msk_w, info


def expected_scaled_box(box, centroid, s):
    """Analytic box after scaling by s about the centroid used by chamber_warp."""
    return scale_box_about(box, centroid, s)
