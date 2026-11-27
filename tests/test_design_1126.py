"""2026-11-26 design: two-stage runs, main-recipe rule, vision-tower check, coordinate check,
smoke guard, analysis contrasts and the edge-change figure."""
import importlib.util
import json
import os
import struct
import subprocess
import sys

import numpy as np
import pytest

from helpers import analyze, nola  # noqa: F401  (nola: fixture)

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIPE = os.path.join(REPO, "scripts", "pipeline")


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


R = load(os.path.join(PIPE, "lf_runs.py"), "lf_runs")


# ---------------------------------------------------------------- T1 two-stage runs
def test_run_table_two_stages_and_checkpoints():
    assert "vlm_a_seed2" not in R.RUNS and "vlm_a_vt" in R.RUNS
    assert {f"vlm_a_fold{k}" for k in range(5)} <= set(R.RUNS)
    assert R.checkpoint_dir("vlm_a_seed0", 1) == "vlm_a_seed0/checkpoint-400"
    assert R.checkpoint_dir("vlm_a_seed0", 3) == "vlm_a_seed0/checkpoint-1200"
    assert R.checkpoint_dir("vlm_a_seed0", 6) == "vlm_a_seed0_s2/checkpoint-1200"
    assert R.checkpoint_dir("vlm_a_fold2", 4) == "vlm_a_fold2_s2/checkpoint-320"
    assert R.expected("vlm_b")["max_steps"] == R.expected("vlm_a_seed0")["max_steps"] == 1200
    assert R.expected("vlm_a_fold0")["max_steps"] == 960
    s2 = R.expected("vlm_c_s2")
    assert s2["adapter_name_or_path"] == "run/vlm/vlm_c/checkpoint-1200"
    assert R.expected("vlm_a_vt")["freeze_vision_tower"] is False
    assert R.expected("vlm_a_vt_s2")["freeze_vision_tower"] is False
    assert R.expected("smoke_vt")["freeze_vision_tower"] is False
    assert R.arm_name("vlm_a_seed0", 6) == "vlm_a_ep6"
    assert R.arm_name("vlm_a_seed1", 3) == "vlm_a_seed1_ep3"
    assert R.arm_name("vlm_a_fold1", 6) == "vlm_ep6"


def test_configs_on_disk_match_the_run_table():
    r = subprocess.run([sys.executable, "-I", os.path.join(PIPE, "make_lf_configs.py"),
                        "--out", os.path.join(REPO, "configs", "lf"), "--check"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


# ---------------------------------------------------------------- main-recipe rule
def test_main_recipe_rule():
    C = load(os.path.join(PIPE, "choose_main_recipe.py"), "cmr")
    assert C.decide(0.80, 0.80) == 6
    assert C.decide(0.80, 0.795) == 6           # within 0.01
    assert C.decide(0.80, 0.789) == 3           # ep6 lower by more than 0.01
    assert C.decide(0.70, 0.75) == 6


def test_main_recipe_script(tmp_path):
    from fth.contract import pred_row, write_jsonl
    idx = [{"split": "val", "pid": "patient9050", "view": v, "phase": ph, "W": 100, "H": 100,
            "box_px": {"lv": [10, 10, 50, 50], "la": [20, 60, 60, 90]}}
           for v in ("2CH", "4CH") for ph in ("ED", "ES")]
    (tmp_path / "i.json").write_text(json.dumps(idx))
    good = [pred_row("patient9050", r["view"], r["phase"], s, "clean",
                     [b / 100 for b in r["box_px"][s]]) for r in idx for s in ("lv", "la")]
    bad = [pred_row("patient9050", r["view"], r["phase"], s,
                    "clean", None) for r in idx for s in ("lv", "la")]
    write_jsonl(good, str(tmp_path / "e3.jsonl"))
    write_jsonl(bad, str(tmp_path / "e6.jsonl"))
    out = tmp_path / "mr.json"
    r = subprocess.run([sys.executable, "-I", os.path.join(PIPE, "choose_main_recipe.py"),
                        "--ep3", str(tmp_path / "e3.jsonl"), "--ep6", str(tmp_path / "e6.jsonl"),
                        "--index", str(tmp_path / "i.json"), "--out", str(out)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    m = json.load(open(out))
    assert m["main_epochs"] == 3 and m["inputs"]["pooled_mean_iou_ep3"] == pytest.approx(1.0)


# ---------------------------------------------------------------- T3 vision-tower check
def write_fake_safetensors(path, names):
    header = {n: {"dtype": "F32", "shape": [1], "data_offsets": [4 * i, 4 * i + 4]}
              for i, n in enumerate(names)}
    h = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h + b"\0" * 4 * len(names))


@pytest.mark.parametrize("vision,expect,ok", [(False, "no", True), (True, "yes", True),
                                              (True, "no", False), (False, "yes", False)])
def test_adapter_targets(tmp_path, vision, expect, ok):
    lm = ["base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight"]
    vt = ["base_model.model.model.visual.blocks.0.attn.qkv.lora_A.weight"]
    write_fake_safetensors(tmp_path / "adapter_model.safetensors", lm + (vt if vision else []))
    r = subprocess.run([sys.executable, "-I", os.path.join(PIPE, "check_adapter_targets.py"),
                        str(tmp_path), "--expect-vision", expect], capture_output=True, text=True)
    assert (r.returncode == 0) == ok, r.stdout


def test_adapter_targets_projector_never(tmp_path):
    names = ["base_model.model.model.language_model.layers.0.mlp.up_proj.lora_B.weight",
             "base_model.model.model.visual.merger.mlp.0.lora_A.weight"]
    write_fake_safetensors(tmp_path / "adapter_model.safetensors", names)
    r = subprocess.run([sys.executable, "-I", os.path.join(PIPE, "check_adapter_targets.py"),
                        str(tmp_path), "--expect-vision", "no"], capture_output=True, text=True)
    assert r.returncode == 1 and "projector" in r.stdout


# ---------------------------------------------------------------- smoke guard
def test_smoke_guard():
    G = load(os.path.join(PIPE, "smoke_guard.py"), "sg")
    sm = {"s_per_step": 7.5, "peak_gpu_memory_mib": 30 * 1024,
          "torch_peak": {"max_memory_reserved_gb": 28.0}}
    assert G.verdict(sm)[0] is None                          # no limits: nothing changes
    assert G.verdict(sm, max_sps=8.0, max_gb=31.0)[0] is None
    msg, sps, peak = G.verdict(sm, max_sps=7.0)
    assert msg.startswith("SMOKE GUARD STOP") and "s/step 7.50 > limit 7.00" in msg
    msg, _, peak = G.verdict(sm, max_gb=29.0)
    assert peak == pytest.approx(30.0) and "30.0 GB > limit 29.0 GB" in msg
    assert "\n" not in msg


def test_smoke_guard_cli(tmp_path):
    p = tmp_path / "smoke.json"
    p.write_text(json.dumps({"s_per_step": 9.0}))
    st = tmp_path / "STATUS"
    g = os.path.join(PIPE, "smoke_guard.py")
    r = subprocess.run([sys.executable, "-I", g, str(p), "--status", str(st)],
                       capture_output=True, text=True)
    assert r.returncode == 0 and not st.exists()
    r = subprocess.run([sys.executable, "-I", g, str(p), "--max-s-per-step", "8",
                        "--status", str(st)], capture_output=True, text=True)
    assert r.returncode == 1 and st.read_text().count("\n") == 1


def test_smoke_report_memory(tmp_path):
    rows = [{"current_steps": i, "loss": 1.0 - 0.02 * i, "elapsed_time": f"0:00:{7 * i:02d}"}
            for i in range(1, 9)]
    (tmp_path / "log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp_path / "mem.log").write_text("1000\n21000\n\n18000\n")
    (tmp_path / "t.json").write_text(json.dumps({"max_memory_allocated_gb": 20.5}))
    out = tmp_path / "o.json"
    r = subprocess.run([sys.executable, "-I", os.path.join(PIPE, "smoke_report.py"),
                        str(tmp_path / "log.jsonl"), "--gpu-mem-log", str(tmp_path / "mem.log"),
                        "--torch-mem", str(tmp_path / "t.json"), "--out", str(out)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    s = json.load(open(out))
    assert s["peak_gpu_memory_mib"] == 21000 and s["torch_peak"]["max_memory_allocated_gb"] == 20.5
    assert s["s_per_step"] == pytest.approx(7.0)


# ---------------------------------------------------------------- T4 coordinate check
def test_coords_score_conventions():
    CC = load(os.path.join(REPO, "scripts", "coords_check.py"), "cc")
    q = {"qid": "syn000", "w": 560, "h": 448, "W": 630, "H": 519, "gt_input_px": [100, 80, 300, 240]}
    gt = q["gt_input_px"]
    raws = [{"qid": "syn000", "raw": json.dumps({"present": True, "bbox_2d": gt})}]
    res = CC.score([q], raws)
    assert res["best_convention"] == "model_input_px" and res["parse_rate"] == 1.0
    # an answer in 0-1000 units is recognized as such
    n1000 = [round(gt[0] / 560 * 1000), round(gt[1] / 448 * 1000), round(gt[2] / 560 * 1000),
             round(gt[3] / 448 * 1000)]
    res = CC.score([q], [{"qid": "syn000", "raw": json.dumps({"bbox_2d": n1000})}])
    assert res["best_convention"] == "norm_1000"
    # original-pixel answers
    orig = [gt[0] * 630 / 560, gt[1] * 519 / 448, gt[2] * 630 / 560, gt[3] * 519 / 448]
    res = CC.score([q], [{"qid": "syn000", "raw": json.dumps({"bbox_2d": orig})}])
    assert res["best_convention"] == "original_px"


def test_coords_make(tmp_path):
    CC = load(os.path.join(REPO, "scripts", "coords_check.py"), "cc2")
    idx = tmp_path / "i.json"
    idx.write_text(json.dumps([{"W": 630, "H": 519}, {"W": 630, "H": 519}, {"W": 549, "H": 469}]))
    qs = CC.make(str(idx), str(tmp_path / "w"), n=4)
    from PIL import Image
    for q in qs:
        im = Image.open(tmp_path / "w" / q["image"])
        assert im.size == (q["w"], q["h"]) and q["w"] % 28 == 0 and q["h"] % 28 == 0
        x1, y1, x2, y2 = q["gt_input_px"]
        a = np.asarray(im)
        assert a[y1:y2, x1:x2].mean() > 200 and a[:y1].mean() < 80


# ---------------------------------------------------------------- analysis contrasts
def test_named_contrasts_follow_the_main_recipe():
    A = load(os.path.join(REPO, "scripts", "analyze.py"), "an")
    for E in (3, 6):
        c = {lab: (x, y) for lab, x, y in A.named_contrasts(E)}
        assert c["P1: U-Net - VLM-A (main)"] == ("unet", f"vlm_a_ep{E}")
        assert c["P2: detector - VLM-A (main)"] == ("detector", f"vlm_a_ep{E}")
        assert c["P1, other length"] == ("unet", f"vlm_a_ep{9 - E}")
        assert c["P1, seed 1 VLM vs seed-1 U-Net"] == ("unet_seed1", f"vlm_a_seed1_ep{E}")
        assert c["P2, seed 1 VLM vs seed-0 detector"] == ("detector", f"vlm_a_seed1_ep{E}")
        assert c["vision-tower arm - VLM-A (main)"] == (f"vlm_a_vt_ep{E}", f"vlm_a_ep{E}")
        assert c["VLM-A epoch 6 - epoch 3"] == ("vlm_a_ep6", "vlm_a_ep3")
        assert set(A.share_arms(E)) == {"vlm_a_ep3", "vlm_a_ep6", "vlm_a_vt_ep3", "vlm_a_vt_ep6",
                                        "detector"}


# ---------------------------------------------------------------- T7 figure
def test_edge_changes_slope_equals_centered_r_sys():
    from fth import figures as F
    from fth import metrics as M
    rng = np.random.default_rng(0)
    idx, preds = [], {}
    pats = [f"patient9{i:03d}" for i in range(12)]
    dts, dps, views = [], [], []
    for p in pats:
        for v in ("2CH", "4CH"):
            b0 = np.array([0.30, 0.10, 0.70, 0.60]) + rng.normal(0, 0.01, 4)
            dt = rng.normal(0, 0.02, 4)
            dp = 0.5 * dt + rng.normal(0, 0.005, 4)
            p0 = b0 + rng.normal(0, 0.01, 4)
            for ph, bt, bp in (("ED", b0, p0), ("ES", b0 + dt, p0 + dp)):
                idx.append({"split": "val", "pid": p, "view": v, "phase": ph, "W": 100, "H": 100,
                            "box_px": {"lv": list(bt * 100)}})
                preds[(f"{p}_{v}_{ph}", "lv", "clean")] = {"status": "box", "box": list(bp)}
            dts.append(dt)
            dps.append(dp)
            views.append(v)
    dt_c, dp_c, miss, _ = F.centered_edge_changes(idx, preds, "val", pats)
    assert miss == 0
    assert F.slope(dt_c, dp_c) == pytest.approx(M.r_centered(np.array(dps), np.array(dts),
                                                            np.array(views)))


def test_edge_figure_prints_the_analysis_centered_r_sys(nola, tmp_path, monkeypatch, capsys):
    """PRESPEC section 1: the slope printed in the edge-change figure equals the analysis value
    of centered R_sys. The real scripts/analyze.py and the real 'make_figures.py edges' path run
    on the same synthetic index and predictions; the text drawn on the figure is captured."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.axes import Axes
    from fth.contract import pred_row, write_jsonl
    index = json.load(open(os.path.join(nola["der"], "index_val.json")))
    ref = {(r["pid"], r["view"], r["phase"]): r for r in index}
    rng = np.random.default_rng(3)
    jit = {}
    rows = []
    for q in json.load(open(os.path.join(nola["out"], "queries_val.json"))):
        box = [0.30, 0.20, 0.70, 0.70]
        if q["struct"] == "lv" and q["cond"] == "clean":
            k = (q["pid"], q["view"])
            r0, r1 = ref[(*k, "ED")], ref[(*k, "ES")]
            b0 = np.array(r0["box_px"]["lv"]) / [r0["W"], r0["H"], r0["W"], r0["H"]]
            b1 = np.array(r1["box_px"]["lv"]) / [r1["W"], r1["H"], r1["W"], r1["H"]]
            jit.setdefault(k, rng.normal(0, 0.004, 4))
            b = b0 + jit[k] if q["phase"] == "ED" else \
                b0 + jit[k] + 0.6 * (b1 - b0) + rng.normal(0, 0.003, 4)
            box = list(b)
        rows.append(pred_row(q["pid"], q["view"], q["phase"], q["struct"], q["cond"], box))
    write_jsonl(rows, str(tmp_path / "v.jsonl"))
    r = analyze(nola, tmp_path, {"vlm_a_ep6": tmp_path / "v.jsonl"})
    assert r.returncode == 0, r.stderr
    m = json.load(open(tmp_path / "an" / "metrics.json"))
    node = m["responsiveness"]["vlm_a_ep6"]["lv"]
    est = node["centered"]["est"]
    assert node.get("interpretable", True) and 0.3 < est < 0.9, node
    drawn_text = []
    orig = Axes.text
    monkeypatch.setattr(Axes, "text", lambda self, x, y, s, *a, **k: (
        drawn_text.append(str(s)), orig(self, x, y, s, *a, **k))[1])
    MF = load(os.path.join(REPO, "scripts", "make_figures.py"), "make_figures")
    monkeypatch.setattr(sys, "argv", [
        "make_figures.py", "edges", "--metrics", str(tmp_path / "an" / "metrics.json"),
        "--index", os.path.join(nola["der"], "index_val.json"), "--vlm", str(tmp_path / "v.jsonl"),
        "--vlm-label", "VLM", "--root", nola["root"], "--main-recipe", str(tmp_path / "none.json"),
        "--out", str(tmp_path / "fig" / "edges")])
    MF.main()
    info = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    drawn = info["panels"]["VLM"]["slope"]
    assert drawn == pytest.approx(est, abs=5e-4)          # metrics.json keeps 3-4 decimals
    printed = [t for t in drawn_text if t.startswith("slope ")]
    assert printed == [f"slope {est:.2f}"], printed       # the number on the figure


def test_edge_figure_pending_panel(tmp_path):
    from fth import figures as F
    dt = np.array([[0.01, -0.02, 0.0, 0.01], [-0.01, 0.02, 0.0, -0.01]])
    res = F.edge_change_figure([("VLM", "vlm", (dt, dt * 0.5)), ("Detector", "detector", None),
                                ("U-Net", "unet", (dt, dt))], str(tmp_path / "f"),
                               [("P1", (0.3, 0.1, 0.5), "test"), ("P2", None, "test")],
                               formats=("png",))
    assert res["panels"]["Detector"] is None and res["panels"]["VLM"]["slope"] == pytest.approx(0.5)
    assert res["intervals"]["P2"] is None and os.path.isfile(tmp_path / "f.png")
