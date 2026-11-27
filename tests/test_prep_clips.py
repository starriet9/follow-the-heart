"""scripts/prep_clips.py on the synthetic tree: clip selection, ED->ES order, queries, meta."""
import json
import os
import subprocess
import sys

import numpy as np

from fake_camus import make_root
from fth.contract import pred_row, validate_rows
from fth.predio import read_predictions, write_predictions

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN = ["patient9001", "patient9002"]
VAL = ["patient9050", "patient9051", "patient9052", "patient9053"]


def test_prep_clips_val(tmp_path):
    root = make_root(tmp_path, TRAIN, VAL, n_seq=5, reverse_pids=("patient9051",),
                     bad_cfg_pids=("patient9052",), quality={"patient9053": "Poor"})
    out, der = str(tmp_path / "prep"), str(tmp_path / "der")
    env = {k: v for k, v in os.environ.items() if k != "FTH_UNSEAL_TEST"}
    r = subprocess.run([sys.executable, "-I", os.path.join(REPO, "scripts", "prep_clips.py"),
                        "--split", "val", "--root", root, "--out", out, "--derived", der,
                        "--workers", "2"], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    rep = json.loads(r.stdout)
    assert rep["filtered_out_by_quality"] == {"Poor": 1}
    assert rep["excluded_lv_area_inconsistent"] == ["patient9052_4CH"]
    assert rep["clips"] == 2 and rep["frames"] == 10 and rep["queries"] == 20
    meta = json.load(open(os.path.join(der, "clips_meta_val.json")))["clips"]
    fwd, rev = meta["patient9050_4CH"], meta["patient9051_4CH"]
    assert fwd["order_ed_to_es"] == ["f00", "f01", "f02", "f03", "f04"] and fwd["ed_first"]
    assert rev["order_ed_to_es"] == ["f04", "f03", "f02", "f01", "f00"] and not rev["ed_first"]
    assert rev["ed_idx"] == 4 and rev["es_idx"] == 0 and fwd["frame_rate"] == 30.0
    # LV box shrinks from ED to ES along the cfg order
    lv = {f["phase"]: f["lv"] for f in rev["frames"]}
    w = [lv[p][2] - lv[p][0] for p in rev["order_ed_to_es"]]
    assert w[0] > w[-1]
    qs = json.load(open(os.path.join(out, "queries_clips_val.json")))
    assert {q["cond"] for q in qs} == {"clip"} and {q["struct"] for q in qs} == {"lv", "la"}
    q0 = qs[0]
    assert q0["qid"] == f"{q0['pid']}_{q0['view']}_{q0['phase']}|{q0['struct']}|clip"
    assert all(os.path.isfile(os.path.join(out, q["image"])) for q in qs)
    seg = np.load(os.path.join(out, "seg_clips_val.npz"))
    assert seg["img"].shape == (10, 288, 384)
    imgs = open(os.path.join(out, "clips_images_val.txt")).read().split()
    assert len(imgs) == 10
    # clip rows pass both validators
    rows = [pred_row(q["pid"], q["view"], q["phase"], q["struct"], "clip", [.1, .1, .5, .5])
            for q in qs]
    assert validate_rows(rows, qs) == 20
    p = str(tmp_path / "c.jsonl")
    write_predictions(p, rows)
    preds, _ = read_predictions(p)
    assert len(preds) == 20


def test_clip_cond_is_not_a_frame_phase_elsewhere(tmp_path):
    import pytest
    p = str(tmp_path / "bad.jsonl")
    open(p, "w").write(json.dumps({"qid": "patient0001_4CH_f03|lv|clean", "pid": "patient0001",
                                   "view": "4CH", "phase": "f03", "struct": "lv",
                                   "cond": "clean", "status": "none", "box_norm": None}) + "\n")
    with pytest.raises(ValueError):
        read_predictions(p)
