"""Shared helpers of the public tests: subprocess runners, a synthetic CAMUS tree with an absent LA
mask (fixture `nola`), fake prediction files, synthetic results folders and weight trees."""
import hashlib
import json
import os
import shutil
import subprocess
import sys

import pytest

from fake_camus import make_root
from fth.contract import pred_row, write_jsonl


REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIPE = os.path.join(REPO, "scripts", "pipeline")
TRAIN = ["patient9001", "patient9002"]
VAL = ["patient9050", "patient9051", "patient9052", "patient9053"]
NO_LA = ("patient9051", "4CH", "ES")


def run(args, env_extra=None, cwd=REPO):
    env = {k: v for k, v in os.environ.items() if k != "FTH_UNSEAL_TEST"}
    env.update(env_extra or {})
    return subprocess.run(args, capture_output=True, text=True, env=env, cwd=cwd)


def py(*args, **kw):
    return run([sys.executable, "-I", *args], **kw)


@pytest.fixture(scope="module")
def nola(tmp_path_factory):
    base = tmp_path_factory.mktemp("nola")
    root = make_root(base, TRAIN, VAL, no_la=(NO_LA,))
    out, der = str(base / "prep"), str(base / "der")
    r = py(os.path.join(REPO, "scripts", "build_index.py"), "--root", root, "--split", "val",
           "--out", os.path.join(der, "index_val.json"), "--workers", "2")
    assert r.returncode == 0, r.stderr
    r = py(os.path.join(REPO, "scripts", "prep_data.py"), "--root", root, "--split", "val",
           "--out", out, "--derived", der, "--index", "", "--workers", "2")
    assert r.returncode == 0, r.stderr
    return {"base": base, "root": root, "out": out, "der": der}


def fake_preds_for(queries, path, offset=0.0, drop=0):
    rows = []
    for q in queries[drop:]:
        rows.append(pred_row(q["pid"], q["view"], q["phase"], q["struct"], q["cond"],
                             [0.30 + offset, 0.20, 0.70 + offset, 0.70]))
    write_jsonl(rows, path)


def analyze(nola, tmp_path, arms, extra=()):
    args = [os.path.join(REPO, "scripts", "analyze.py"), "--split", "val", "--root", nola["root"],
            "--index", os.path.join(nola["der"], "index_val.json"),
            "--prior", os.path.join(REPO, "results", "prior_train.json"),
            "--warp-truth", os.path.join(nola["der"], "warp_truth_val.json"),
            "--main-recipe", str(tmp_path / "none.json"), "--out", str(tmp_path / "an")]
    for n, p in arms.items():
        args += ["--arm", f"{n}={p}"]
    return py(*args, *extra)


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def s2_folder(root, arms, leftovers=()):
    out = root / "out"
    (out / "preds").mkdir(parents=True)
    lines = []
    for a in list(arms) + list(leftovers):
        p = out / "preds" / f"{a}_test.jsonl"
        p.write_text(json.dumps({"arm": a}) + "\n")
        if a in arms:
            lines.append(f"{sha(p)}  preds/{p.name}\n")
    (out / "markers.txt").write_text("".join(f"test_{a}.done\n" for a in arms))
    (out / "preds_test.sha256").write_text("".join(lines))
    return out


def manifest_tree(tmp_path, drop=None):
    import hashlib
    w = tmp_path / "w"
    files = {"vlm/vlm_a_seed0/checkpoint-1200/adapter_model.safetensors": b"a3",
             "vlm/vlm_a_seed0/checkpoint-1200/adapter_config.json": b"c3",
             "vlm/vlm_a_seed0_s2/checkpoint-1200/adapter_model.safetensors": b"a6",
             "vlm/vlm_a_seed0_s2/checkpoint-1200/adapter_config.json": b"c6",
             "det_A_seed0/model_last.pt": b"d", "unet_seed0/model_last.pt": b"u",
             "vlm/vlm_vlm_a_seed0/checkpoint-1200/adapter_model.safetensors": b"stale"}
    refs = tmp_path / "refs"          # pre-flight references (synthetic; never the real ones)
    refs.mkdir(exist_ok=True)
    for stem in ("vlm_a_ep3", "vlm_a_ep6", "det_A_seed0", "unet_seed0"):
        (refs / f"{stem}_val.jsonl").write_bytes(stem.encode())
        files[f"preflight_ref/{stem}_val.jsonl"] = stem.encode()
    for rel, data in files.items():
        if rel == drop:
            continue
        (w / rel).parent.mkdir(parents=True, exist_ok=True)
        (w / rel).write_bytes(data)
    return w, {rel: hashlib.sha256(d).hexdigest() for rel, d in files.items()}


def manifest_tree_refs(tmp_path):
    w = tmp_path / "w"
    files = {"vlm/vlm_a_seed0/checkpoint-1200/adapter_model.safetensors": b"a3",
             "vlm/vlm_a_seed0/checkpoint-1200/adapter_config.json": b"{}",
             "vlm/vlm_a_seed0_s2/checkpoint-1200/adapter_model.safetensors": b"a6",
             "vlm/vlm_a_seed0_s2/checkpoint-1200/adapter_config.json": b"{}",
             "det_A_seed0/model_last.pt": b"d", "unet_seed0/model_last.pt": b"u"}
    for f, b in files.items():
        (w / f).parent.mkdir(parents=True, exist_ok=True)
        (w / f).write_bytes(b)
    refs = tmp_path / "refs"
    refs.mkdir()
    for s in ("vlm_a_ep3", "vlm_a_ep6", "det_A_seed0", "unet_seed0"):
        (refs / f"{s}_val.jsonl").write_text(f'{{"ref": "{s}"}}\n')
    return w, refs


def make_pipeline_tree(tmp_path):
    """A temporary copy of the code tree (scripts, configs, the frozen results inputs), for tests
    that run pipeline scripts: lib.sh creates run/ under the tree it belongs to."""
    t = tmp_path / "tree"
    t.mkdir()
    for d in ("scripts", "configs"):
        shutil.copytree(os.path.join(REPO, d), t / d, ignore=shutil.ignore_patterns("__pycache__"))
    (t / "results").mkdir()
    for f in ("main_recipe.json", "prior_train.json", "w0_gate.json"):
        p = os.path.join(REPO, "results", f)
        if os.path.isfile(p):
            shutil.copy(p, t / "results" / f)
    return t
