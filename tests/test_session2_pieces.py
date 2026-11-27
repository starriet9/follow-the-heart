"""Session-2 pieces that run in seconds: arm table, guards, LA count, zero-shot rule, manifest.
"""
import json
import os
import subprocess
import sys

import pytest

from fth.contract import pred_row, write_jsonl

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARMS = ["zeroshot", "vlm_a_ep1", "vlm_a_ep2", "vlm_a_ep3", "vlm_a_ep4", "vlm_a_ep5", "vlm_a_ep6",
        "vlm_a_seed1_ep3", "vlm_a_seed1_ep6", "vlm_a_vt_ep3", "vlm_a_vt_ep6",
        "vlm_a_vt_seed1_ep3", "vlm_a_vt_seed1_ep6", "vlm_b_ep3",
        "vlm_b_ep6", "vlm_c_ep3", "vlm_c_ep6", "detector", "detector_seed1", "detector_seed2",
        "unet", "unet_seed1", "unet_seed2", "detector_b100"]


def arm_rows():
    rows = [ln.rstrip("\n").split("\t") for ln in open(os.path.join(
        REPO, "scripts", "pipeline", "arms.tsv")) if ln.strip() and not ln.startswith("#")]
    return {r[0]: r for r in rows}


def test_arm_table_fixed_names_and_weights():
    t = arm_rows()
    assert list(t) == ARMS
    assert all(len(r) == 6 for r in t.values())
    assert t["vlm_a_ep3"][2] == "vlm/vlm_a_seed0/checkpoint-1200"
    assert t["vlm_a_ep6"][2] == "vlm/vlm_a_seed0_s2/checkpoint-1200"
    assert t["vlm_a_ep4"][2] == "vlm/vlm_a_seed0_s2/checkpoint-400"
    assert t["vlm_a_vt_ep6"][2] == "vlm/vlm_a_vt_s2/checkpoint-1200"
    assert {a for a, r in t.items() if r[4] in ("yes", "main")} == {
        "zeroshot", "vlm_a_ep3", "vlm_a_ep6", "detector", "unet", "vlm_a_vt_ep3", "vlm_a_vt_ep6"}
    # the clip column 'main' (one arm at the main length): VLM-A and the vision-tower run
    assert {a for a, r in t.items() if r[4] == "main"} == {
        "vlm_a_ep3", "vlm_a_ep6", "vlm_a_vt_ep3", "vlm_a_vt_ep6"}
    # epochs 1, 2, 4, 5 are validation-only (dose curve); everything else goes to the test run
    assert {a for a, r in t.items() if r[5] == "no"} == {"vlm_a_ep1", "vlm_a_ep2", "vlm_a_ep4",
                                                        "vlm_a_ep5"}
    assert t["detector"][3] == "det_A_seed0" and t["unet"][3] == "unet_seed0"
    # the labeling detector is optional: analyzed / run on test only if it was trained
    assert t["detector_b100"][5] == "optional" and t["detector_b100"][2] == "det_B100_seed0/model_last.pt"


def run_bash(cmd, cwd, env_extra=None):
    env = {k: v for k, v in os.environ.items() if k != "FTH_UNSEAL_TEST"}
    env.update(env_extra or {})
    return subprocess.run(["bash", "-c", cmd], cwd=cwd, capture_output=True, text=True, env=env)


@pytest.mark.parametrize("unseal,frozen,draft,ok", [
    (None, "a" * 40, False, False), ("1", None, False, False), ("1", "abc", False, False),
    ("1", "a" * 40, True, False), ("1", "a" * 40, False, True)])
def test_require_unsealed(tmp_path, unseal, frozen, draft, ok):
    (tmp_path / "scripts" / "pipeline").mkdir(parents=True)
    for f in ("lib.sh", "arms.tsv"):
        (tmp_path / "scripts" / "pipeline" / f).write_text(
            open(os.path.join(REPO, "scripts", "pipeline", f)).read())
    if frozen:
        (tmp_path / "PRESPEC.frozen").write_text(frozen + "\n")
    (tmp_path / "PRESPEC.md").write_text("**Status: DRAFT, not frozen.**\n" if draft else "x\n")
    r = run_bash("source scripts/pipeline/lib.sh && require_unsealed && echo PASSED", tmp_path,
                 {"FTH_UNSEAL_TEST": unseal} if unseal else None)
    assert ("PASSED" in r.stdout) == ok, r.stdout + r.stderr


def test_la_count(tmp_path):
    idx = [{"view": v, "box_px": {"la": None if (v, i) == ("2CH", 0) else [0, 0, 1, 1]}}
           for v in ("2CH", "4CH") for i in range(3)]
    p = tmp_path / "i.json"
    p.write_text(json.dumps(idx))
    out = tmp_path / "o.json"
    r = subprocess.run([sys.executable, "-I", os.path.join(REPO, "scripts", "pipeline",
                                                           "la_count.py"),
                        "--index", str(p), "--out", str(out)], capture_output=True, text=True)
    assert r.returncode == 0 and "5 of 6 (A2C 2, A4C 3)" in r.stdout
    assert json.load(open(out))["matches"] is False


def test_zs_vs_prior_rule(tmp_path):
    prior = {"prior_normalized_boxes_train": {f"{v}/{s}": [0.2, 0.2, 0.6, 0.6]
                                              for v in ("2CH", "4CH") for s in ("lv", "la")}}
    (tmp_path / "prior.json").write_text(json.dumps(prior))
    idx, rows = [], []
    for k, pid in enumerate(("patient9101", "patient9102")):
        for v in ("2CH", "4CH"):
            for ph in ("ED", "ES"):
                idx.append({"split": "test", "pid": pid, "view": v, "phase": ph, "W": 100,
                            "H": 100, "box_px": {"lv": [10, 10, 50, 50], "la": [40, 60, 80, 90]}})
                rows.append(pred_row(pid, v, ph, "lv", "clean", [0.1, 0.1, 0.5, 0.5]))  # exact
                rows.append(pred_row(pid, v, ph, "la", "clean", None))               # miss
    (tmp_path / "idx.json").write_text(json.dumps(idx))
    write_jsonl(rows, str(tmp_path / "zs.jsonl"))
    r = subprocess.run([sys.executable, "-I", os.path.join(REPO, "scripts", "pipeline",
                                                           "zs_vs_prior.py"),
                        "--pred", str(tmp_path / "zs.jsonl"), "--index", str(tmp_path / "idx.json"),
                        "--split", "test", "--prior", str(tmp_path / "prior.json")],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip().splitlines()[-1] == "lv"


def test_freeze_manifest_and_verify(tmp_path):
    w = tmp_path / "weights"
    files = {"det_A_seed0/model_last.pt": b"det", "unet_seed0/model_last.pt": b"unet"}
    for ck in ("vlm_a_seed0/checkpoint-1200", "vlm_a_seed0_s2/checkpoint-1200"):
        for f in ("adapter_model.safetensors", "adapter_config.json"):
            files[f"vlm/{ck}/{f}"] = (ck + f).encode()
    for rel, data in files.items():
        (w / rel).parent.mkdir(parents=True, exist_ok=True)
        (w / rel).write_bytes(data)
    refs = tmp_path / "refs"          # synthetic pre-flight references (never the real ones)
    refs.mkdir()
    for stem in ("vlm_a_ep3", "vlm_a_ep6", "det_A_seed0", "unet_seed0"):
        (refs / f"{stem}_val.jsonl").write_text(stem)
    out = tmp_path / "weights.sha256"
    r = run_bash(f"FTH_PREFLIGHT_REF_DIR={refs} bash scripts/pipeline/freeze_weights_manifest.sh {w} {out}", REPO)
    assert r.returncode == 0, r.stdout + r.stderr
    lines = out.read_text().split("\n")
    assert sum(bool(x) for x in lines) == 10
    assert any(x.endswith("  det_A_seed0/model_last.pt") for x in lines)
    ok = run_bash(f"cd {w} && sha256sum --strict -c {out}", REPO)
    assert ok.returncode == 0
    (w / "det_A_seed0" / "model_last.pt").write_bytes(b"tampered")
    assert run_bash(f"cd {w} && sha256sum --strict -c {out}", REPO).returncode != 0
    # without the U-Net seed 0 (a required arm) nothing is written
    (w / "unet_seed0" / "model_last.pt").unlink()
    out2 = tmp_path / "w2.sha256"
    r = run_bash(f"FTH_PREFLIGHT_REF_DIR={refs} bash scripts/pipeline/freeze_weights_manifest.sh {w} {out2}", REPO)
    assert r.returncode != 0 and not out2.exists()
