"""Pseudo-label writer (VLM-C) with a fake detector prediction file."""
import json
import os
import subprocess
import sys

import pytest

from fth.contract import pred_row, write_jsonl
from fth.prep import QUERY_STRUCTS, frame_key, lf_row, query_prompt
from fth.prompts import format_answer, parse_answer
from fth.pseudo import abs_root_from_rows, build_camus_c

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIDS = ["patient9001", "patient9002", "patient9003"]
W, H, w, h = 560, 448, 560, 448  # VLM size == original size in this fake


def fake_det():
    det = {}
    for i, pid in enumerate(PIDS):
        for v in ("2CH", "4CH"):
            for ph in ("ED", "ES"):
                k = frame_key(pid, v, ph)
                det[f"img/{k}.png"] = {"key": k, "pid": pid, "view": v, "phase": ph, "w": w,
                                       "h": h, "W": W, "H": H,
                                       "boxes": [[100, 50, 300, 250], [150, 250, 320, 400],
                                                 [90, 120, 140, 200], [280, 100, 330, 180]],
                                       "labels": [1, 2, 3, 4]}
    return det


def fake_preds(det, others):
    """Perfect boxes, except: 9002 2CH ED wall_r missing; 9003 4CH ES la shifted (IoU < 0.5);
    9003 2CH ES lv degenerate (zero area after rounding)."""
    rows = []
    for e in det.values():
        if e["pid"] not in others:
            continue
        for s, b, lab in zip(QUERY_STRUCTS, e["boxes"], e["labels"]):
            bn = [b[0] / w, b[1] / h, b[2] / w, b[3] / h]
            if (e["key"], s) == ("patient9002_2CH_ED", "wall_r"):
                bn = None
            if (e["key"], s) == ("patient9003_4CH_ES", "la"):
                bn = [(b[0] + 120) / w, b[1] / h, (b[2] + 120) / w, b[3] / h]
            if (e["key"], s) == ("patient9003_2CH_ES", "lv"):
                bn = [0.5, 0.5, 0.5003, 0.6]
            rows.append(pred_row(e["pid"], e["view"], e["phase"], s, "clean", bn))
    return rows


def rows_b_for(det, pids, root="/srv/prep"):
    return [lf_row(os.path.join(root, rel), e["view"], s, b, W, H)
            for rel, e in det.items() if e["pid"] in pids
            for s, b in zip(QUERY_STRUCTS, e["boxes"])]


def test_build_camus_c():
    det = fake_det()
    others = PIDS[1:]
    rows_b = rows_b_for(det, PIDS[:1])
    preds = {r["qid"]: r for r in fake_preds(det, others)}
    assert abs_root_from_rows(rows_b) == "/srv/prep"
    rows_c, q = build_camus_c(rows_b, det, preds, others, "/srv/prep")
    assert rows_c[:len(rows_b)] == rows_b
    added = rows_c[len(rows_b):]
    assert len(added) == 2 * 4 * 4 - 2  # one missing, one degenerate
    for r in added:
        ans = r["messages"][1]["content"]
        assert parse_answer(ans)["status"] == "box" and '"present": false' not in ans
        assert r["images"][0].startswith("/srv/prep/img/patient900")
    # order: patient, view, phase, structure; first added row = 9002 2CH ED lv
    assert added[0]["images"] == ["/srv/prep/img/patient9002_2CH_ED.png"]
    assert added[0]["messages"][0]["content"] == "<image>" + query_prompt("2CH", "lv")
    assert added[0]["messages"][1]["content"] == format_answer([100, 50, 300, 250])
    assert q["wall_r"]["missing"] == 1 and q["wall_r"]["samples_written"] == 7
    assert q["lv"]["zero_area_after_rounding"] == 1 and q["lv"]["samples_written"] == 7
    assert q["lv"]["n_frames"] == 8 and q["lv"]["mean_iou"] == pytest.approx(7 / 8)
    assert q["la"]["recall_at_0.5"] == pytest.approx(7 / 8) and q["la"]["missing"] == 0
    assert q["wall_l"]["mean_iou"] == pytest.approx(1.0)


def test_missing_prediction_row_raises():
    det = fake_det()
    preds = {r["qid"]: r for r in fake_preds(det, PIDS[1:])}
    preds.pop("patient9003_4CH_ED|wall_l|clean")
    with pytest.raises(KeyError):
        build_camus_c([], det, preds, PIDS[1:], "/x")


def test_cli(tmp_path):
    root = tmp_path / "camus"
    (root / "database_split").mkdir(parents=True)
    (root / "database_split" / "subgroup_training.txt").write_text("\n".join(PIDS) + "\n")
    (root / "database_split" / "subgroup_validation.txt").write_text("patient9050\n")
    prep = tmp_path / "prep"
    (prep / "lf").mkdir(parents=True)
    det = fake_det()
    json.dump({"classes": {}, "images": det}, open(prep / "det_train.json", "w"))
    rows_b = rows_b_for(det, PIDS[:1], root=str(prep))
    json.dump(rows_b, open(prep / "lf" / "camus_B.json", "w"))
    write_jsonl(fake_preds(det, PIDS[1:]), str(tmp_path / "pred.jsonl"))
    qo = tmp_path / "quality.json"
    env = {k: v for k, v in os.environ.items() if k != "FTH_UNSEAL_TEST"}
    r = subprocess.run([sys.executable, "-I", os.path.join(REPO, "scripts", "make_pseudolabels.py"),
                        "--pred", str(tmp_path / "pred.jsonl"), "--prep", str(prep), "--root",
                        str(root), "--n-expert", "1", "--quality-out", str(qo)],
                       capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    rows_c = json.load(open(prep / "lf" / "camus_C.json"))
    assert rows_c[:16] == rows_b and len(rows_c) == 16 + 30
    s = json.load(open(qo))
    assert s["samples_pseudo"] == 30 and s["frame_structures_left_out"] == 2
    assert set(s["quality_vs_expert_boxes"]) == set(QUERY_STRUCTS)
    assert "patient9002" not in json.dumps(s)  # aggregates only
