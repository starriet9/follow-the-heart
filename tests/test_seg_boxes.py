"""U-Net arm: label map -> boxes path, network shapes and loss."""
import numpy as np
import pytest
from PIL import Image

from fake_camus import synthetic_frame
from fth.boxes import iou, norm_box
from fth.prep import SEG_H, SEG_W, ref_boxes
from fth.seg import label_map_to_boxes, largest_cc, seg_to_boxes_norm, upsample_labels


def down(msk):
    return np.asarray(Image.fromarray(msk).resize((SEG_W, SEG_H), Image.NEAREST))


@pytest.mark.parametrize("theta", [0.0, 12.0, -9.0])
def test_reference_mask_round_trip_close_to_reference_boxes(theta):
    _, msk = synthetic_frame(400, 480, theta_deg=theta)
    H, W = msk.shape
    ref = {k: norm_box(b, W, H) for k, b in ref_boxes(msk).items()}
    got = seg_to_boxes_norm(down(msk), W, H)
    assert iou(got["lv"], ref["lv"]) > 0.95 and iou(got["la"], ref["la"]) > 0.95
    assert got["wall_l"] is not None and got["wall_r"] is not None
    assert iou(got["wall_l"], ref["wall_l"]) > 0.8 and iou(got["wall_r"], ref["wall_r"]) > 0.8


def test_full_size_identity_path_equals_reference_construction():
    _, msk = synthetic_frame(400, 480, theta_deg=5.0)
    assert label_map_to_boxes(msk) == ref_boxes(msk)


def test_upsample_shape_and_labels():
    lab = np.zeros((SEG_H, SEG_W), np.uint8)
    lab[10:20, 30:40] = 3
    up = upsample_labels(lab, 630, 519)
    assert up.shape == (519, 630) and set(np.unique(up)) == {0, 3}


def test_specks_do_not_move_boxes():
    _, msk = synthetic_frame(400, 480)
    clean = label_map_to_boxes(msk)
    noisy = msk.copy()
    noisy[380:384, 20:24] = 1   # stray LV speck far from the heart
    noisy[5:8, 470:473] = 3     # stray LA speck
    got = label_map_to_boxes(noisy)
    assert got == clean


def test_empty_prediction_gives_none():
    got = seg_to_boxes_norm(np.zeros((SEG_H, SEG_W), np.uint8), 480, 400)
    assert got == {"lv": None, "la": None, "wall_l": None, "wall_r": None}


def test_largest_cc_four_connectivity():
    m = np.zeros((10, 10), bool)
    m[0:3, 0:3] = True
    m[3, 3] = True  # diagonal neighbor only: separate 4-connected component
    assert largest_cc(m).sum() == 9


def test_unet_forward_and_loss():
    import torch
    from fth.seg import augment, build_unet, loss_fn
    torch.manual_seed(0)
    net = build_unet()
    x = torch.rand(2, 1, 64, 96)
    y = torch.randint(0, 4, (2, 64, 96))
    xa, ya = augment(x, y)
    assert xa.shape == x.shape and ya.shape == y.shape and ya.dtype == torch.long
    out = net(xa)
    assert out.shape == (2, 4, 64, 96)
    loss = loss_fn(out, ya)
    assert torch.isfinite(loss) and loss.item() > 0
    # 5 encoder levels, base width 32
    assert [e[0].out_channels for e in net.enc] == [32, 64, 128, 256, 512]
