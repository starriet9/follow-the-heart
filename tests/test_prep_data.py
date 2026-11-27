"""scripts/prep_data.py on a synthetic CAMUS tree: counts with --limit, query coverage, seal."""
import collections
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from fake_camus import make_root
from fth.prep import (CONDS, QUERY_STRUCTS, WARP_CONDS, frame_key, make_qid, query_prompt,
                      warp_name)
from fth.prompts import parse_answer

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN = [f"patient90{i:02d}" for i in range(1, 4)]
VAL = ["patient9050", "patient9051"]


def run_prep(root, out, derived, *args, env=None):
    cmd = [sys.executable, "-I", os.path.join(REPO, "scripts", "prep_data.py"), "--root", root,
           "--out", out, "--derived", derived, "--index", "", "--workers", "2", *args]
    e = dict(os.environ)
    e.pop("FTH_UNSEAL_TEST", None)
    e.update(env or {})
    return subprocess.run(cmd, capture_output=True, text=True, env=e)


@pytest.fixture(scope="module")
def prepped(tmp_path_factory):
    base = tmp_path_factory.mktemp("fake")
    root = make_root(base, TRAIN, VAL)
    out, derived = str(base / "prep"), str(base / "derived")
    r = run_prep(root, out, derived, "--split", "train", "val", "--limit", "2")
    assert r.returncode == 0, r.stderr
    return root, out, derived


def test_counts_with_limit(prepped):
    _, out, derived = prepped
    rep = json.load(open(os.path.join(out, "prep_report.json")))
    tr, va = rep["train"], rep["val"]
    assert tr["patients"] == 2 and tr["frames"] == 8
    assert tr["lf_camus_A"] == 2 * 4 * 4 and tr["lf_camus_B"] == 2 * 4 * 4  # B = first <=100
    assert tr["seg_arrays"] == 8 and tr["det_images"] == 8 and tr["det_boxes"] == 32
    assert va["patients"] == 2 and va["frames"] == 8
    assert va["queries"] == 8 * 8 and va["warp_truth"] == 8 * 4 and va["seg_arrays"] == 8 * 5
    assert len(json.load(open(os.path.join(out, "lf", "camus_A.json")))) == 32
    info = json.load(open(os.path.join(out, "lf", "dataset_info.json")))
    assert set(info) == {"camus_A", "camus_B", "camus_C"}
    truth = json.load(open(os.path.join(derived, "warp_truth_val.json")))
    assert len(truth) == 32 and all(len(b) == 4 for b in truth.values())


def test_query_coverage(prepped):
    _, out, _ = prepped
    qs = json.load(open(os.path.join(out, "queries_val.json")))
    assert len({q["qid"] for q in qs}) == len(qs)
    per_frame = collections.defaultdict(set)
    for q in qs:
        key = frame_key(q["pid"], q["view"], q["phase"])
        assert q["qid"] == make_qid(key, q["struct"], q["cond"])
        assert q["cond"] in CONDS and q["struct"] in QUERY_STRUCTS
        assert q["prompt"] == query_prompt(q["view"], q["struct"])
        assert os.path.isfile(os.path.join(out, q["image"])) and not os.path.isabs(q["image"])
        if q["cond"] == "clean":
            assert q["image"] == f"img/{key}.png"
        else:
            s, tag = WARP_CONDS[q["cond"]]
            assert q["struct"] == s and q["image"] == f"img/{warp_name(key, s, tag)}.png"
        per_frame[key].add((q["struct"], q["cond"]))
    want = {(s, "clean") for s in QUERY_STRUCTS} | {(s, c) for c, (s, _) in WARP_CONDS.items()}
    assert len(per_frame) == 8 and all(v == want for v in per_frame.values())
    # only validation patients are queried
    assert {q["pid"] for q in qs} == set(VAL)


def test_images_lf_det_seg_consistent(prepped):
    from PIL import Image
    _, out, _ = prepped
    det = json.load(open(os.path.join(out, "det_train.json")))
    assert det["classes"] == {"lv": 1, "la": 2, "wall_l": 3, "wall_r": 4}
    rows = json.load(open(os.path.join(out, "lf", "camus_A.json")))
    # order: patient, view, phase, structure; answers equal the rounded detector boxes
    i = 0
    for rel, e in det["images"].items():
        im = Image.open(os.path.join(out, rel))
        assert im.size == (e["w"], e["h"]) and max(im.size) == 560
        assert e["w"] % 28 == 0 and e["h"] % 28 == 0
        assert e["labels"] == [1, 2, 3, 4]
        for s, b in zip(QUERY_STRUCTS, e["boxes"]):
            r = rows[i]
            assert r["images"] == [os.path.join(os.path.abspath(out), rel)]
            assert r["messages"][0]["content"] == "<image>" + query_prompt(e["view"], s)
            p = parse_answer(r["messages"][1]["content"])
            assert p["status"] == "box"
            assert p["box"] == [float(round(v)) for v in b]
            i += 1
    assert i == len(rows)
    seg = np.load(os.path.join(out, "seg_val.npz"))
    assert seg["img"].shape[1:] == (288, 384) and seg["msk"].max() == 3
    keys = [str(k) for k in seg["key"]]
    assert sum("_warp_" in k for k in keys) == 32
    assert set(seg["W"]) == {480} and set(seg["H"]) == {400}


def test_abs_root_and_determinism(prepped, tmp_path):
    root, out, _ = prepped
    out2 = str(tmp_path / "prep2")
    r = run_prep(root, out2, str(tmp_path / "d2"), "--split", "train", "--limit", "2",
                 "--abs-root", "/srv/prep")
    assert r.returncode == 0, r.stderr
    a = json.load(open(os.path.join(out, "lf", "camus_A.json")))
    b = json.load(open(os.path.join(out2, "lf", "camus_A.json")))
    assert all(x["images"][0].startswith("/srv/prep/img/") for x in b)
    assert [x["messages"] for x in a] == [x["messages"] for x in b]
    for f in ("det_train.json",):
        assert open(os.path.join(out, f)).read() == open(os.path.join(out2, f)).read()


def test_test_split_is_sealed(prepped, tmp_path):
    root, _, _ = prepped
    r = run_prep(root, str(tmp_path / "p"), str(tmp_path / "d"), "--split", "test")
    assert r.returncode != 0 and "SealedSplitError" in r.stderr
    assert not os.path.exists(tmp_path / "p" / "queries_test.json")


def test_build_index_split_names_and_seal(prepped, tmp_path):
    root, _, _ = prepped
    script = os.path.join(REPO, "scripts", "build_index.py")
    env = {k: v for k, v in os.environ.items() if k != "FTH_UNSEAL_TEST"}
    out = str(tmp_path / "index_val.json")
    r = subprocess.run([sys.executable, "-I", script, "--root", root, "--split", "val", "--out",
                        out, "--workers", "2"], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    recs = json.load(open(out))
    assert len(recs) == len(VAL) * 4 and {x["split"] for x in recs} == {"val"}
    assert set(recs[0]["box_px"]) == {"lv", "la", "myo", "wall_l", "wall_r"}
    r = subprocess.run([sys.executable, "-I", script, "--root", root, "--split", "test", "--out",
                        str(tmp_path / "t.json")], capture_output=True, text=True, env=env)
    assert r.returncode != 0 and "SealedSplitError" in r.stderr
    assert not os.path.exists(tmp_path / "t.json")
