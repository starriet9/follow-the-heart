"""chamber_warp(keep_sector=...): the ultrasound fan outline stays fixed by default."""
import math

import numpy as np
import pytest

from fth.boxes import tight_box
from fth.sector import sector_mask
from fth.warp import _smoothstep, chamber_warp


def _old_chamber_warp(img, msk, label, scale=1.10, outer=2.0, margin=1.05):
    """Verbatim copy of chamber_warp before the keep_sector option (reference for bit-identity)."""
    from scipy.ndimage import map_coordinates
    H, W = msk.shape
    sel = msk == label
    ys, xs = np.nonzero(sel)
    cx, cy = xs.mean() + 0.5, ys.mean() + 0.5
    b = tight_box(sel)
    a = max(cx - b[0], b[2] - cx) * math.sqrt(2) * margin
    c = max(cy - b[1], b[3] - cy) * math.sqrt(2) * margin
    r_max = outer * 1.5 + 2
    r = np.linspace(0, r_max, 20001)
    g = np.where(r <= 1, scale, np.where(r >= outer, 1.0,
                 1 + (scale - 1) * (1 - _smoothstep((r - 1) / (outer - 1)))))
    f = r * g
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    u, v = (xx + 0.5 - cx) / a, (yy + 0.5 - cy) / c
    r_out = np.sqrt(u * u + v * v)
    r_in = np.where(r_out < f[-1], np.interp(r_out, f, r), r_out)
    fac = np.where(r_out > 1e-9, r_in / np.maximum(r_out, 1e-9), 1.0 / scale)
    src_x = cx + (xx + 0.5 - cx) * fac - 0.5
    src_y = cy + (yy + 0.5 - cy) * fac - 0.5
    img_w = map_coordinates(img.astype(np.float32), [src_y, src_x], order=1, mode="constant",
                            cval=0.0)
    img_w = np.clip(np.rint(img_w), 0, 255).astype(np.uint8)
    msk_w = map_coordinates(msk, [src_y, src_x], order=0, mode="constant", cval=0).astype(np.uint8)
    return img_w, msk_w


def fan_frame(H=320, W=400, half_angle_deg=35, radius=300, seed=0):
    """Synthetic echo-like frame: textured fan (apex at the top center), black outside except a
    few isolated specks (as on real frames: non-zero pixels just outside the estimated sector).
    Label 1 = a disc close to the right fan edge, label 3 = a disc lower in the fan."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W].astype(float)
    dx, dy = xx + 0.5 - W / 2, yy + 0.5
    ang = np.degrees(np.arctan2(dx, dy))
    fan = (np.hypot(dx, dy) <= radius) & (np.abs(ang) <= half_angle_deg)
    img = np.where(fan, rng.integers(30, 220, size=(H, W)), 0).astype(np.uint8)
    img[5, 5] = img[300, 390] = img[10, 380] = 77  # isolated specks outside the fan
    msk = np.zeros((H, W), np.uint8)
    # disc 1 near the right edge of the fan at depth ~180 (edge x ~ 200 + 180*tan35 = 326)
    msk[(xx + 0.5 - 290) ** 2 + (yy + 0.5 - 180) ** 2 <= 30 ** 2] = 1
    msk[(xx + 0.5 - 200) ** 2 + (yy + 0.5 - 240) ** 2 <= 25 ** 2] = 3
    return img, msk


@pytest.mark.parametrize("scale", [1.10, 0.90])
@pytest.mark.parametrize("label", [1, 3])
def test_keep_sector_false_is_bit_identical_to_old(scale, label):
    img, msk = fan_frame()
    iw, mw, _ = chamber_warp(img, msk, label, scale=scale, keep_sector=False)
    iw0, mw0 = _old_chamber_warp(img, msk, label, scale=scale)
    assert iw.dtype == iw0.dtype and np.array_equal(iw, iw0)
    assert np.array_equal(mw, mw0)


@pytest.mark.parametrize("scale", [1.10, 0.90])
def test_keep_sector_restores_original_outside_fan(scale):
    img, msk = fan_frame()
    sec = sector_mask(img)
    iw_off, mw_off, _ = chamber_warp(img, msk, 1, scale=scale, keep_sector=False)
    iw_on, mw_on, info = chamber_warp(img, msk, 1, scale=scale)  # default keep_sector=True
    # mask untouched by the sector step
    assert np.array_equal(mw_on, mw_off)
    # inside the original fan: identical to the plain warp; outside: identical to the original
    assert np.array_equal(iw_on[sec], iw_off[sec])
    assert np.array_equal(iw_on[~sec], img[~sec])
    assert info["n_restored"] == int(np.count_nonzero(iw_off[~sec] != img[~sec]))
    assert info["n_outside_sector"] == int((~sec).sum())
    # the sector re-estimated on the warped image stays within one pixel of the original one
    # (convex-hull rasterization may add single edge pixels) and, for the enlargement, loses none
    from scipy import ndimage as ndi
    sec_w = sector_mask(iw_on)
    assert not (sec_w & ~ndi.binary_dilation(sec)).any()
    if scale > 1:
        assert not (sec & ~sec_w).any()


def test_enlargement_near_fan_edge_pushes_content_out_without_keep_sector():
    img, msk = fan_frame()
    sec = sector_mask(img)
    iw_off, _, _ = chamber_warp(img, msk, 1, scale=1.10, keep_sector=False)
    assert np.count_nonzero(iw_off[~sec]) > 0  # the situation keep_sector exists for
    iw_on, _, info = chamber_warp(img, msk, 1, scale=1.10)
    assert info["n_restored"] > 0 and np.array_equal(iw_on[~sec], img[~sec])


def test_clean_and_warped_identical_outside_sector_with_specks():
    img, msk = fan_frame()
    sec = sector_mask(img)
    assert img[5, 5] == 77 and not sec[5, 5]
    for scale in (1.10, 0.90):
        iw, _, _ = chamber_warp(img, msk, 3, scale=scale)
        assert np.array_equal(iw[~sec], img[~sec])  # specks kept, nothing zeroed


def test_mask_only_call_unchanged():
    img, msk = fan_frame()
    none_img, mw, info = chamber_warp(None, msk, 1, scale=1.10)
    assert none_img is None and "n_restored" not in info
    _, mw_ref = _old_chamber_warp(img, msk, 1, scale=1.10)
    assert np.array_equal(mw, mw_ref)
