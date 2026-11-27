import numpy as np
import pytest

from fth.boxes import (center_in_box, center_in_mask_and_fraction, denorm_box, iou, norm_box,
                       scale_box_about, tight_box)
from fth.sizing import box_from_vlm, box_to_vlm, vlm_size


def test_tight_box_convention():
    m = np.zeros((10, 20), bool)
    m[2:5, 3:8] = True  # rows 2..4, cols 3..7
    assert tight_box(m) == [3.0, 2.0, 8.0, 5.0]
    assert tight_box(np.zeros((4, 4), bool)) is None


def test_iou():
    a = [0, 0, 10, 10]
    assert iou(a, a) == pytest.approx(1.0)
    assert iou(a, [10, 0, 20, 10]) == 0.0
    assert iou(a, [5, 0, 15, 10]) == pytest.approx(50 / 150)
    assert iou(a, None) == 0.0
    assert iou([0, 0, 0, 0], [0, 0, 0, 0]) == 0.0


def test_norm_roundtrip():
    b = [10.0, 20.0, 110.0, 220.0]
    assert denorm_box(norm_box(b, 549, 389), 549, 389) == pytest.approx(b)
    assert norm_box(None, 1, 1) is None


def test_center_in_box():
    assert center_in_box([4, 4, 6, 6], [0, 0, 10, 10])
    assert not center_in_box([20, 20, 30, 30], [0, 0, 10, 10])
    assert not center_in_box(None, [0, 0, 10, 10])


def test_center_in_mask_and_fraction():
    m = np.zeros((20, 20), bool)
    m[5:15, 5:10] = True
    cin, frac = center_in_mask_and_fraction([5, 5, 10, 15], m)
    assert cin == 1.0 and frac == pytest.approx(1.0)
    cin, frac = center_in_mask_and_fraction([5, 5, 15, 15], m)  # center (10, 10) -> col 10 off
    assert cin == 0.0 and frac == pytest.approx(0.5)
    assert center_in_mask_and_fraction(None, m) == (0.0, 0.0)
    # box partly outside the image: center outside -> 0, fraction on the clipped part
    cin, frac = center_in_mask_and_fraction([-30, 5, 10, 15], m)
    assert cin == 0.0 and frac == pytest.approx(0.5)


def test_scale_box_about():
    assert scale_box_about([0, 0, 10, 10], (5, 5), 1.1) == pytest.approx([-0.5, -0.5, 10.5, 10.5])


@pytest.mark.parametrize("W,H", [(549, 389), (389, 549), (800, 600), (1181, 708), (100, 100),
                                 (560, 20)])
def test_vlm_size(W, H):
    w, h = vlm_size(W, H)
    assert w % 28 == 0 and h % 28 == 0
    assert max(w, h) == 560
    assert min(w, h) >= 28
    # aspect error at most half a patch on the short side
    if W >= H:
        assert abs(h - H * 560 / W) <= 14
    else:
        assert abs(w - W * 560 / H) <= 14


def test_vlm_size_known():
    assert vlm_size(549, 389) == (560, 392)


def test_box_vlm_roundtrip():
    b = [12.0, 30.0, 200.0, 300.0]
    assert box_from_vlm(box_to_vlm(b, 549, 389), 549, 389) == pytest.approx(b)
    assert box_to_vlm(None, 549, 389) is None
