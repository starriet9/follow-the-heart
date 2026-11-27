"""Wall-segment construction on synthetic horseshoe masks (upright and tilted)."""
import numpy as np
import pytest

from fth.boxes import box_center
from fth.walls import MIN_SEGMENT_PX, SIDE_TO_STRUCT, wall_segments


def synthetic_heart(theta_deg=0.0, H=400, W=400):
    """Labels in a heart frame (u across, v along the axis from apex (v=0) to base (v=L)),
    rotated by theta about the image center. LV: half-ellipse apex + rectangle; myocardium: a
    12-px shell around the LV, open at the base; LA: block below the base.
    Returns (msk, u, v) with per-pixel heart-frame coordinates."""
    yy, xx = np.mgrid[0:H, 0:W].astype(float)
    th = np.deg2rad(theta_deg)
    cx, cy = W / 2, 60.0
    dx, dy = xx - cx, yy - cy
    # heart axis direction (down when theta = 0), rotated by theta (counter-clockwise on screen)
    ax_ = np.array([-np.sin(th), np.cos(th)])
    perp = np.array([np.cos(th), np.sin(th)])  # +u = image-right when theta = 0
    v = dx * ax_[0] + dy * ax_[1]
    u = dx * perp[0] + dy * perp[1]
    a, L, cap, wall = 50.0, 200.0, 70.0, 12.0

    def inside(u, v, grow):
        aa, cc = a + grow, cap + grow
        top = (v < cap) & ((u / aa) ** 2 + ((v - cap) / cc) ** 2 <= 1)
        body = (v >= cap) & (np.abs(u) <= aa) & (v <= L)
        return top | body
    lv = inside(u, v, 0)
    shell = inside(u, v, wall) & ~lv & (v <= L)
    la = (np.abs(u) <= a) & (v > L) & (v <= L + 80)
    msk = np.zeros((H, W), np.uint8)
    msk[shell] = 2
    msk[lv] = 1
    msk[la] = 3
    return msk, u, v


@pytest.mark.parametrize("theta", [0.0, 25.0, -20.0])
def test_wall_segments_sides_and_centers(theta):
    msk, u, v = synthetic_heart(theta)
    ws = wall_segments(msk, return_masks=True)
    assert ws["base_fallback"] is None and ws["base_k"] == 1
    for sd, sign in (("wall_l", -1), ("wall_r", 1)):
        seg = ws["masks"][sd]
        d = ws[sd]
        assert d["exists"] and d["n_px"] >= MIN_SEGMENT_PX and not d["multi_component"]
        # correct heart-frame side (u < 0 is image-left for these tilts)
        assert np.all(np.sign(u[seg]) == sign)
        # middle third along the axis (apex at v ~ -wall... base at v = L): loose check
        assert 40 < v[seg].mean() < 160
        # tight box center lies on the myocardium mask
        cx, cy = box_center(d["box"])
        assert msk[int(cy), int(cx)] == 2
    # image-left segment is left of image-right segment
    assert box_center(ws["wall_l"]["box"])[0] < box_center(ws["wall_r"]["box"])[0]


def test_wall_segments_fallback_when_la_far():
    msk, _, _ = synthetic_heart(0.0)
    # move LA 20 px away from the LV: no LV pixel within 5 px -> 'nearest_la' fallback
    la = msk == 3
    msk[la] = 0
    msk[np.roll(la, 20, axis=0)] = 3
    ws = wall_segments(msk)
    assert ws["base_fallback"] == "nearest_la" and ws["base_k"] is None
    assert ws["wall_l"]["exists"] and ws["wall_r"]["exists"]


def test_wall_segments_no_la():
    msk, _, _ = synthetic_heart(0.0)
    msk[msk == 3] = 0
    ws = wall_segments(msk)
    assert ws["base_fallback"] == "basal_rows"
    assert ws["wall_l"]["exists"] and ws["wall_r"]["exists"]


def test_multi_component_keeps_largest():
    msk, u, v = synthetic_heart(0.0)
    ws0 = wall_segments(msk, return_masks=True)
    seg = ws0["masks"]["wall_l"]
    rows = np.nonzero(seg.any(1))[0]
    cut = rows[len(rows) // 3]
    msk[cut:cut + 3][seg[cut:cut + 3]] = 0  # break the left segment into two pieces
    ws = wall_segments(msk)
    assert ws["wall_l"]["multi_component"] and ws["wall_l"]["n_components"] == 2
    assert ws["wall_l"]["n_px"] < ws["wall_l"]["n_px_raw"]


def test_side_table_complete():
    assert set(SIDE_TO_STRUCT["4CH"].values()) == {"septum", "lateral"}
    assert set(SIDE_TO_STRUCT["2CH"].values()) == {"anterior", "inferior"}
