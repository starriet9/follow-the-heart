"""Detector plumbing (class ids, boxes, schedule, native scale) and the prediction contract."""
import math

import pytest
import torch

from fth.boxes import norm_box
from fth.contract import pred_row, validate_rows
from fth.det import (NUM_CLASSES, check_native_scale, image_tensor, lr_at, target_from_ann,
                     top_per_class)
from fth.prep import DET_CLASS, DET_STRUCT, QUERY_STRUCTS
from fth.sizing import box_from_vlm, box_to_vlm, vlm_size


def test_class_ids_round_trip():
    assert DET_CLASS == {"lv": 1, "la": 2, "wall_l": 3, "wall_r": 4} and NUM_CLASSES == 5
    assert all(DET_STRUCT[DET_CLASS[s]] == s for s in QUERY_STRUCTS)
    assert [DET_STRUCT[c] for c in (1, 2, 3, 4)] == list(QUERY_STRUCTS)


def test_pixel_normalized_round_trip():
    W, H = 630, 519
    w, h = vlm_size(W, H)
    b = [101.0, 52.0, 377.0, 300.0]
    bv = box_to_vlm(b, W, H)
    # normalizing in VLM-size pixels equals normalizing in original pixels
    assert [x for x in (bv[0] / w, bv[1] / h, bv[2] / w, bv[3] / h)] == pytest.approx(
        norm_box(b, W, H))
    assert box_from_vlm(bv, W, H) == pytest.approx(b)


def test_image_and_target_tensors():
    import numpy as np
    img = (np.arange(12, dtype=np.uint8).reshape(3, 4) * 20)
    t = image_tensor(img)
    assert t.shape == (3, 3, 4) and t.dtype == torch.float32
    assert torch.equal(t[0], t[2]) and float(t[0, 2, 3]) == pytest.approx(220 / 255)
    tg = target_from_ann({"boxes": [[1, 2, 3, 4], [5, 6, 7, 8]], "labels": [2, 4]})
    assert tg["boxes"].shape == (2, 4) and tg["boxes"].dtype == torch.float32
    assert tg["labels"].tolist() == [2, 4] and tg["labels"].dtype == torch.int64


def test_top_per_class_and_missing_class():
    out = {"boxes": torch.tensor([[10., 20., 110., 220.], [12., 22., 100., 200.],
                                  [0., 0., 56., 28.], [50., 50., 60., 60.]]),
           "scores": torch.tensor([0.3, 0.9, 0.5, 0.01]),
           "labels": torch.tensor([1, 1, 2, 3])}
    r = top_per_class(out, w=560, h=448)
    assert r["lv"][0] == pytest.approx([12 / 560, 22 / 448, 100 / 560, 200 / 448])
    assert r["lv"][1] == pytest.approx(0.9)
    assert r["la"][0] == pytest.approx([0, 0, 0.1, 28 / 448])
    assert r["wall_l"][1] == pytest.approx(0.01)  # low score still counts
    assert r["wall_r"] is None


def test_lr_schedule():
    assert lr_at(0) == pytest.approx(0.01 / 500)
    assert lr_at(499) == pytest.approx(0.01)
    assert lr_at(500) == pytest.approx(0.01)
    assert lr_at(500 + 1750) == pytest.approx(0.005)
    assert lr_at(3999) == pytest.approx(0.01 * 0.5 * (1 + math.cos(math.pi * 3499 / 3500)))
    assert lr_at(3999) < 1e-7
    lrs = [lr_at(i) for i in range(500, 4000)]
    assert all(a >= b for a, b in zip(lrs, lrs[1:]))


def test_native_scale_check():
    from torchvision.models.detection.transform import GeneralizedRCNNTransform
    mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    tr = GeneralizedRCNNTransform(560, 560, mean, std)
    tr.eval()
    sizes = [(560, 448), (560, 476), (504, 560), (560, 560), (560, 336)]
    assert check_native_scale(tr, sizes) == sizes
    tr.train()
    assert check_native_scale(tr, sizes) == sizes
    with pytest.raises(AssertionError):
        check_native_scale(GeneralizedRCNNTransform(800, 1333, mean, std).eval(), [(560, 448)])


def test_model_head_has_five_classes():
    from fth.det import build_model
    m = build_model(pretrained=False)
    assert m.roi_heads.box_predictor.cls_score.out_features == 5
    assert m.roi_heads.box_predictor.bbox_pred.out_features == 20
    assert m.transform.min_size == (560,) and m.transform.max_size == 560
    # as torchvision's COCO_V1 builder: frozen batch norm with eps 0, conv1 + layer1 frozen
    from torchvision.ops.misc import FrozenBatchNorm2d
    assert {x.eps for x in m.modules() if isinstance(x, FrozenBatchNorm2d)} == {0.0}
    frozen = [n for n, p in m.named_parameters() if not p.requires_grad]
    assert frozen and all(n.startswith(("backbone.body.conv1", "backbone.body.layer1"))
                          for n in frozen)


def test_contract_rows_and_validation():
    q = [{"qid": "patient0200_2CH_ED|lv|clean", "pid": "patient0200", "view": "2CH",
          "phase": "ED", "struct": "lv", "cond": "clean"},
         {"qid": "patient0200_2CH_ED|la|warp_la_090", "pid": "patient0200", "view": "2CH",
          "phase": "ED", "struct": "la", "cond": "warp_la_090"}]
    rows = [pred_row("patient0200", "2CH", "ED", "lv", "clean", [0.1, 0.2, 0.3, 0.4]),
            pred_row("patient0200", "2CH", "ED", "la", "warp_la_090", None)]
    assert rows[0]["status"] == "box" and rows[1]["status"] == "none"
    assert [r["qid"] for r in rows] == [x["qid"] for x in q]
    assert validate_rows(rows, q, allowed_status=("box", "none")) == 2
    with pytest.raises(ValueError):
        validate_rows(rows[:1], q)
    with pytest.raises(ValueError):  # wrong chamber under a warp condition
        validate_rows([pred_row("patient0200", "2CH", "ED", "lv", "warp_la_110", None)])
    bad = dict(rows[0], status="declined")
    with pytest.raises(ValueError):
        validate_rows([bad], allowed_status=("box", "none"))
    with pytest.raises(ValueError):
        validate_rows([dict(rows[0], box_norm=[0.1, 0.2, 0.3])])


def test_rows_readable_by_analysis_reader(tmp_path):
    """Rows written by the detector / U-Net path are accepted by the analysis reader."""
    from fth.contract import write_jsonl
    from fth.predio import read_predictions
    rows = [pred_row("patient0200", "4CH", "ES", "wall_r", "clean", [0.1, 0.2, 0.3, 0.4]),
            pred_row("patient0200", "4CH", "ES", "lv", "warp_lv_110", None)]
    p = str(tmp_path / "p.jsonl")
    write_jsonl(rows, p)
    preds, info = read_predictions(p)
    assert info["n_rows"] == 2
    assert preds[("patient0200_4CH_ES", "wall_r", "clean")] == {
        "status": "box", "box": [0.1, 0.2, 0.3, 0.4]}
    assert preds[("patient0200_4CH_ES", "lv", "warp_lv_110")]["status"] == "none"
