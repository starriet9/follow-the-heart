"""Session-2 scripts of scripts/pipeline on synthetic data: arm selection per results folder,
the weight manifest and required arms, the collect lock, the pre-flight comparison, the plan
and job order, the stop-after-pre-flight mode, the final status, the resume guards of an
interrupted session, the end of inference and the local test analysis."""
import copy
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time

import pytest

from fake_camus import make_root


from helpers import PIPE, REPO, analyze, manifest_tree, manifest_tree_refs, py, run, s2_folder, sha

sys.path.insert(0, os.path.join(REPO, "scripts"))


def test_select_arms_needs_markers_and_checksums(tmp_path):
    d = tmp_path / "out"
    (d / "preds").mkdir(parents=True)
    (d / "preds" / "vlm_a_ep3_val.jsonl").write_text("{}\n")
    (d / "preds" / "unet_seed0_val.jsonl").write_text("{}\n")
    (d / "markers.txt").write_text("infer_vlm_a_ep3_val.done\nunet_seed0_val.failed\n")
    r = py(os.path.join(PIPE, "select_arms.py"), "--split", "val", "--results", str(d))
    assert r.stdout.strip() == f"vlm_a_ep3={d}/preds/vlm_a_ep3_val.jsonl"
    assert "marker unet_seed0_val.done is absent" in r.stderr
    t = tmp_path / "t"
    (t / "preds").mkdir(parents=True)
    (t / "preds" / "unet_test.jsonl").write_text("{}\n")
    (t / "preds" / "detector_test.jsonl").write_text("{}\n")
    (t / "markers.txt").write_text("test_unet.done\ntest_detector.done\n")
    import hashlib
    h = hashlib.sha256(b"{}\n").hexdigest()
    (t / "preds_test.sha256").write_text(f"{h}  preds/unet_test.jsonl\n")
    r = py(os.path.join(PIPE, "select_arms.py"), "--split", "test", "--results", str(t))
    assert r.stdout.strip() == f"unet={t}/preds/unet_test.jsonl"
    assert "detector_test.jsonl not listed" in r.stderr


@pytest.mark.parametrize("drop", [None, "vlm/vlm_a_seed0_s2/checkpoint-1200/adapter_config.json",
                                  "unet_seed0/model_last.pt"])
def test_freeze_manifest_required_arms(tmp_path, drop):
    w, _ = manifest_tree(tmp_path, drop)
    out = tmp_path / "weights.sha256"
    r = run(["bash", os.path.join(PIPE, "freeze_weights_manifest.sh"), str(w), str(out)],
            {"FTH_PREFLIGHT_REF_DIR": str(tmp_path / "refs")})
    if drop is None:
        assert r.returncode == 0, r.stdout + r.stderr
        assert "ignored stale folder" in r.stderr and "vlm_vlm" not in out.read_text()
        assert len(out.read_text().splitlines()) == 10
    else:
        assert r.returncode != 0 and "REQUIRED ARMS INCOMPLETE" in r.stdout
        assert not out.exists()


def test_check_required_arms_checksum(tmp_path):
    w, h = manifest_tree(tmp_path)
    man = tmp_path / "m.sha256"
    man.write_text("".join(f"{v}  {k}\n" for k, v in h.items() if "vlm_vlm" not in k))
    cra = os.path.join(PIPE, "check_required_arms.py")
    assert py(cra, "--manifest", str(man), "--weights", str(w)).returncode == 0
    (w / "det_A_seed0" / "model_last.pt").write_bytes(b"tampered")
    r = py(cra, "--manifest", str(man), "--weights", str(w))
    assert r.returncode == 1 and "sha256 differs" in r.stdout


def test_select_arms_over_first_and_resumed_folders(tmp_path):
    first = s2_folder(tmp_path / "test", ["unet", "detector"], leftovers=["vlm_a_ep6"])
    resumed = s2_folder(tmp_path / "test_r2", ["vlm_a_ep6"])
    r = py(os.path.join(PIPE, "select_arms.py"), "--split", "test", "--results", str(first),
           str(resumed))
    assert r.returncode == 0, r.stderr
    got = dict(x.split("=", 1) for x in r.stdout.split())
    assert got == {"unet": f"{first}/preds/unet_test.jsonl",
                   "detector": f"{first}/preds/detector_test.jsonl",
                   "vlm_a_ep6": f"{resumed}/preds/vlm_a_ep6_test.jsonl"}
    again = s2_folder(tmp_path / "test_r3", ["unet"])
    r = py(os.path.join(PIPE, "select_arms.py"), "--split", "test", "--results", str(first),
           str(resumed), str(again))
    assert r.returncode != 0 and "done in several result folders" in r.stderr


def test_analyze_test_refuses_without_required_arms(tmp_path):
    """50_analyze_test.sh stops before the analysis when a required arm is not selected."""
    w = tmp_path / "w"
    (w / "scripts").mkdir(parents=True)
    shutil.copytree(os.path.join(REPO, "scripts", "pipeline"), w / "scripts" / "pipeline")
    (w / "scripts" / "pipeline" / "freeze_check.sh").write_text("exit 0\n")
    (w / "configs").symlink_to(os.path.join(REPO, "configs"))
    (w / "src").symlink_to(os.path.join(REPO, "src"))
    (w / "PRESPEC.frozen").write_text("0" * 40 + "\n")
    (w / "PRESPEC.md").write_text("Status: FROZEN\n")
    first = s2_folder(w / "run_s2" / "test", ["unet", "detector", "zeroshot"])
    s2_folder(w / "run_s2" / "test_r2", ["vlm_a_ep6"])
    env = {"FTH_UNSEAL_TEST": "1", "FTH_PY": sys.executable,
           "FTH_RUN_S2_ROOT": "run_s2"}
    r = run(["bash", "scripts/pipeline/50_analyze_test.sh", str(first.relative_to(w)), "an"], env,
            cwd=str(w))
    assert r.returncode == 1, r.stdout + r.stderr
    assert "results folders: run_s2/test/out run_s2/test_r2/out" in r.stdout
    assert "required arms not available" in r.stdout and "vlm_a_ep3" in r.stdout
    assert "vlm_a_ep6" not in r.stdout.split("not available")[1].splitlines()[0]
    # with the override the analysis is attempted (it then fails on the fake files, which is fine)
    env["FTH_ALLOW_MISSING_REQUIRED"] = "1"
    r = run(["bash", "scripts/pipeline/50_analyze_test.sh", str(first.relative_to(w)), "an"], env,
            cwd=str(w))
    assert "WARNING: required arms missing (override FTH_ALLOW_MISSING_REQUIRED=1): vlm_a_ep3" \
        in r.stdout


def test_collect_gives_up_on_a_held_lock(tmp_path):
    w = tmp_path / "w"
    shutil.copytree(os.path.join(REPO, "scripts", "pipeline"), w / "scripts" / "pipeline")
    (w / "run" / "markers").mkdir(parents=True)
    (w / "configs" / "lf").mkdir(parents=True)
    holder = subprocess.Popen(["flock", str(w / "run" / ".collect.lock"), "sleep", "30"])
    try:
        time.sleep(0.5)
        t0 = time.time()
        src = open(w / "scripts" / "pipeline" / "30_collect.sh").read()
        (w / "scripts" / "pipeline" / "30_collect.sh").write_text(
            src.replace("flock -w 60 9", "flock -w 2 9"))   # same code path, shorter wait
        r = run(["bash", "scripts/pipeline/30_collect.sh"], {}, cwd=str(w))
        assert r.returncode == 0 and "lock busy" in r.stderr, r.stdout + r.stderr
        assert time.time() - t0 < 10
        assert not (w / "run" / "out" / "SHA256SUMS").exists()
    finally:
        holder.kill()


def pf_setup(tmp_path, new_rows, ref_rows):
    idx = [{"pid": "patient9050", "view": v, "phase": ph, "W": 100, "H": 100,
            "box_px": {"lv": [20, 20, 60, 60], "la": [30, 60, 70, 90]}}
           for v in ("2CH", "4CH") for ph in ("ED", "ES")]
    q = [{"pid": r["pid"], "view": r["view"], "phase": r["phase"], "struct": s, "cond": "clean"}
         for r in idx for s in ("lv", "la")]
    json.dump(idx, open(tmp_path / "idx.json", "w"))
    json.dump(q, open(tmp_path / "q.json", "w"))

    def write(path, rows):
        with open(path, "w") as f:
            for x, (status, box) in zip(q, rows):
                qid = f"{x['pid']}_{x['view']}_{x['phase']}|{x['struct']}|clean"
                f.write(json.dumps({"qid": qid, "pid": x["pid"], "view": x["view"],
                                    "phase": x["phase"], "struct": x["struct"], "cond": "clean",
                                    "status": status, "box_norm": box}) + "\n")
    write(tmp_path / "new.jsonl", new_rows(q))
    write(tmp_path / "ref.jsonl", ref_rows(q))
    return py(os.path.join(PIPE, "preflight_compare.py"), "--queries", str(tmp_path / "q.json"),
              "--index", str(tmp_path / "idx.json"), "--out", str(tmp_path / "pf.json"),
              "--arm", f"x={tmp_path}/new.jsonl,{tmp_path}/ref.jsonl")


def boxes(q, shift=0.0, miss=()):
    out = []
    for i, x in enumerate(q):
        b = [0.2, 0.2, 0.6, 0.6] if x["struct"] == "lv" else [0.3, 0.6, 0.7, 0.9]
        out.append(("declined", None) if i in miss else ("box", [v + shift for v in b]))
    return out


def test_preflight_compare_pass_and_fail(tmp_path):
    r = pf_setup(tmp_path, boxes, boxes)
    p = json.load(open(tmp_path / "pf.json"))
    assert r.returncode == 0 and p["pass"] and p["arms"]["x"]["share_identical"] == 1.0
    assert p["status"].startswith("PREFLIGHT PASSED")
    # a status mismatch (box vs miss) counts as IoU 0: one of 8 -> agreement 0.875 < 0.97
    r = pf_setup(tmp_path, lambda q: boxes(q, miss=(0,)), boxes)
    p = json.load(open(tmp_path / "pf.json"))
    assert r.returncode == 1 and not p["pass"]
    assert abs(p["arms"]["x"]["agreement_mean_iou"] - 0.875) < 1e-9
    assert p["arms"]["x"]["agreement_min_iou"] == 0.0
    assert p["status"].startswith("PREFLIGHT FAILED")
    # two misses agree; a tiny shift passes (a), the IoU difference is within 0.01 (b)
    r = pf_setup(tmp_path, lambda q: boxes(q, 0.001, miss=(1,)), lambda q: boxes(q, miss=(1,)))
    p = json.load(open(tmp_path / "pf.json"))
    assert r.returncode == 0, p
    # a systematic shift fails both criteria
    r = pf_setup(tmp_path, lambda q: boxes(q, 0.05), boxes)
    p = json.load(open(tmp_path / "pf.json"))
    assert r.returncode == 1 and "agreement" in p["arms"]["x"]["reason"]
    # a missing row fails the arm
    r = pf_setup(tmp_path, lambda q: boxes(q)[:-1], boxes)
    p = json.load(open(tmp_path / "pf.json"))
    assert r.returncode == 1 and "without a row" in p["arms"]["x"]["reason"]


def test_manifest_lists_and_requires_the_references(tmp_path):
    w, refs = manifest_tree_refs(tmp_path)
    env = {"FTH_PREFLIGHT_REF_DIR": str(refs)}
    r = run(["bash", os.path.join(PIPE, "freeze_weights_manifest.sh"), str(w), str(tmp_path / "m")],
            env)
    assert r.returncode == 0, r.stdout + r.stderr
    m = (tmp_path / "m").read_text()
    for s in ("vlm_a_ep3", "vlm_a_ep6", "det_A_seed0", "unet_seed0"):
        assert f" preflight_ref/{s}_val.jsonl\n" in m
    r = py(os.path.join(PIPE, "check_required_arms.py"), "--manifest", str(tmp_path / "m"),
           "--weights", str(w))
    assert r.returncode == 0, r.stdout
    # a reference changed after being copied is detected by the required-arm check ...
    (w / "preflight_ref" / "unet_seed0_val.jsonl").write_text("changed\n")
    r = py(os.path.join(PIPE, "check_required_arms.py"), "--manifest", str(tmp_path / "m"),
           "--weights", str(w))
    assert r.returncode == 1 and "preflight_ref/unet_seed0_val.jsonl sha256 differs" in r.stdout
    # ... and by the manifest script (differs from its source)
    r = run(["bash", os.path.join(PIPE, "freeze_weights_manifest.sh"), str(w), str(tmp_path / "m2")],
            env)
    assert r.returncode == 1 and "differs" in r.stdout
    # a missing reference stops the manifest script
    shutil.rmtree(w / "preflight_ref")
    os.remove(refs / "det_A_seed0_val.jsonl")
    r = run(["bash", os.path.join(PIPE, "freeze_weights_manifest.sh"), str(w), str(tmp_path / "m3")],
            env)
    assert r.returncode == 1 and "det_A_seed0_val.jsonl missing" in r.stdout
    assert not (tmp_path / "m3").exists()
    # a manifest without the references fails the required-arm check
    lines = [ln for ln in m.splitlines(True) if "preflight_ref" not in ln]
    (tmp_path / "m4").write_text("".join(lines))
    r = py(os.path.join(PIPE, "check_required_arms.py"), "--manifest", str(tmp_path / "m4"))
    assert r.returncode == 1 and "preflight_ref/vlm_a_ep3_val.jsonl not listed" in r.stdout


def test_session2_plan_order(pipeline_tree):
    r = run(["bash", "scripts/pipeline/run_session2.sh", "--deadline", "4102444800"],
            {"DRY_RUN": "1"}, cwd=str(pipeline_tree))
    assert r.returncode == 0, r.stdout + r.stderr
    names = [ln.split()[1] for ln in r.stdout.splitlines() if ln.strip().startswith("T+")]
    assert names.index("weights_verified") < names.index("preflight") < names.index("test_data")
    jobs = [n for n in names if n.startswith("test_") and n not in ("test_data", "test_prep")]
    assert jobs[:7] == ["test_vlm_a_ep6", "test_vlm_a_ep3", "test_detector", "test_unet",
                        "test_vlm_a_vt_ep6", "test_vlm_a_vt_ep3", "test_zeroshot"], jobs
    assert {"test_detector_seed1", "test_detector_seed2", "test_unet_seed1",
            "test_unet_seed2"} <= set(jobs)


def test_check_outputs_of_a_session_that_stopped_at_the_preflight(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "markers.txt").write_text("setup.done\nweights_verified.done\npreflight_data.done\n"
                                     "preflight.failed\n")
    r = py(os.path.join(PIPE, "check_test_outputs.py"), str(out))
    assert r.returncode == 1 and "preflight.json missing" in r.stdout
    (out / "preflight.json").write_text('{"pass": false}\n')
    (out / "SHA256SUMS").write_text(f"{sha(out / 'preflight.json')}  ./preflight.json\n")
    r = py(os.path.join(PIPE, "check_test_outputs.py"), str(out))
    assert r.returncode == 0 and "ended before any test stage" in r.stdout


def test_select_arms_rejects_a_cut_off_folder(tmp_path):
    first = s2_folder(tmp_path / "test", ["unet", "vlm_a_ep6"])
    (first / "preds" / "vlm_a_ep6_test.jsonl").write_text('{"cut": "off"}\n')   # cut-off copy
    resumed = s2_folder(tmp_path / "test_r2", ["vlm_a_ep6"])
    r = py(os.path.join(PIPE, "select_arms.py"), "--split", "test", "--results", str(first),
           str(resumed))
    assert r.returncode == 0, r.stderr
    got = dict(x.split("=", 1) for x in r.stdout.split())
    assert got["vlm_a_ep6"] == f"{resumed}/preds/vlm_a_ep6_test.jsonl"
    assert f"vlm_a_ep6: rejected folder {first}: checksum of vlm_a_ep6_test.jsonl differs" in r.stderr


def test_rehearsal_mode_never_reaches_the_test_split(pipeline_tree):
    env = {"FTH_STOP_AFTER_PREFLIGHT": "1"}
    t = str(pipeline_tree)
    P = os.path.join(t, "scripts", "pipeline")
    r = run(["bash", os.path.join(P, "run_session2.sh")], {**env, "FTH_UNSEAL_TEST": "1"}, cwd=t)
    assert r.returncode == 1 and "together with FTH_UNSEAL_TEST=1" in r.stdout
    r = run(["bash", os.path.join(P, "run_session2.sh")], {**env, "DRY_RUN": "1"}, cwd=t)
    assert r.returncode == 0 and "test_data" not in r.stdout and "test_vlm" not in r.stdout
    for s in ("40_test_data.sh", "41_test_prep.sh", "44_test_clips_prep.sh"):
        r = run(["bash", os.path.join(P, s)], {**env, "FTH_UNSEAL_TEST": "1"}, cwd=t)
        assert r.returncode != 0 and "rehearsal mode" in r.stdout, (s, r.stdout)
    for job in ("unet", "zeroshot_warp", "clips:unet"):
        r = run(["bash", os.path.join(P, "42_test_infer.sh"), job], {**env, "FTH_UNSEAL_TEST": "1"},
                cwd=t)
        assert r.returncode != 0 and "rehearsal mode" in r.stdout, (job, r.stdout)


def test_job_order_follows_prespec(pipeline_tree):
    r = run(["bash", "scripts/pipeline/run_session2.sh", "--deadline", "4102444800"],
            {"DRY_RUN": "1"}, cwd=str(pipeline_tree))
    src = open(os.path.join(PIPE, "run_session2.sh")).read()
    jobs = re.search(r"JOBS=\(([^)]*)\)", src).group(1).split()
    assert jobs == ["vlm_a_ep6", "vlm_a_ep3", "detector", "unet", "vlm_a_vt_ep6", "vlm_a_vt_ep3",
                    "zeroshot", "zeroshot_warp",
                    "detector_seed1", "detector_seed2", "unet_seed1", "unet_seed2",
                    "vlm_a_seed1_ep6", "vlm_a_seed1_ep3", "vlm_a_vt_seed1_ep6", "vlm_a_vt_seed1_ep3",
                    "vlm_b_ep6", "vlm_b_ep3", "vlm_c_ep6", "vlm_c_ep3", "detector_b100",
                    "clips_prep", "clips:vlm_a", "clips:vlm_a_vt", "clips:detector", "clips:unet",
                    "clips:zeroshot"]
    names = [ln.split()[1] for ln in r.stdout.splitlines() if ln.strip().startswith("T+")]
    assert names.index("test_unet") < names.index("test_vlm_a_vt_ep6") < names.index("test_zeroshot")
    assert names.index("test_unet_seed2") < names.index("test_clips_prep")
    assert (names.index("test_clips_vlm_a") + 1 == names.index("test_clips_vlm_a_vt")
            < names.index("test_clips_detector"))
    assert names[-1] == "test_clips_zeroshot"


def test_clip_job_of_the_vision_tower_run(pipeline_tree, tmp_path):
    """clips:vlm_a_vt (PRESPEC section 6): the vision-tower adapter at the main length, right
    after clips:vlm_a; skipped as not listed without its weights; never an analysis input."""
    rows = {ln.split("\t")[0]: ln.rstrip("\n").split("\t")
            for ln in open(os.path.join(PIPE, "arms.tsv")) if not ln.startswith("#")}
    assert rows["vlm_a_vt_ep3"][4] == rows["vlm_a_vt_ep6"][4] == "main"
    assert rows["vlm_a_vt_seed1_ep3"][4] == rows["vlm_a_vt_seed1_ep6"][4] == "no"
    t = pipeline_tree
    base = ["det_A_seed0/model_last.pt", "unet_seed0/model_last.pt",
            "preflight_ref/vlm_a_ep3_val.jsonl", "preflight_ref/vlm_a_ep6_val.jsonl",
            "preflight_ref/det_A_seed0_val.jsonl", "preflight_ref/unet_seed0_val.jsonl"] + [
        f"vlm/{c}/checkpoint-1200/{x}" for c in ("vlm_a_seed0", "vlm_a_seed0_s2")
        for x in ("adapter_model.safetensors", "adapter_config.json")]
    vt = [f"vlm/{c}/checkpoint-1200/adapter_model.safetensors" for c in ("vlm_a_vt", "vlm_a_vt_s2")]
    for files, has_vt in ((base, False), (base + vt, True)):
        (t / "weights.sha256").write_text("".join(f"{'0' * 64}  {f}\n" for f in sorted(files)))
        r = run(["bash", "scripts/pipeline/run_session2.sh", "--deadline", "4102444800"],
                {"DRY_RUN": "1"}, cwd=str(t))
        names = [ln.split()[1] for ln in r.stdout.splitlines() if ln.strip().startswith("T+")]
        assert "main training length: 6 epochs" in r.stdout, r.stdout
        if has_vt:
            assert (names.index("test_clips_vlm_a") + 1 == names.index("test_clips_vlm_a_vt")
                    < names.index("test_clips_detector")), names
        else:
            assert "test_clips_vlm_a_vt" not in names and "test_clips_vlm_a" in names
            assert "skip  clips:vlm_a_vt (weights not listed in weights.sha256)" in r.stdout
    # the clip file is display-only: select_arms takes <arm>_test.jsonl of arms.tsv arms only
    out = s2_folder(tmp_path / "test", ["vlm_a_vt_ep6"])
    clip = out / "preds" / "clips_vlm_a_vt_test.jsonl"
    clip.write_text('{"cond": "clip"}\n')
    with open(out / "preds_test.sha256", "a") as f:
        f.write(f"{sha(clip)}  preds/{clip.name}\n")
    with open(out / "markers.txt", "a") as f:
        f.write("test_clips_vlm_a_vt.done\n")
    r = py(os.path.join(PIPE, "select_arms.py"), "--split", "test", "--results", str(out))
    assert r.returncode == 0, r.stderr
    assert r.stdout.split() == [f"vlm_a_vt_ep6={out}/preds/vlm_a_vt_ep6_test.jsonl"], r.stdout


def test_job_loop_stops_at_the_first_job_out_of_time(pipeline_tree):
    import time
    r = run(["bash", "scripts/pipeline/run_session2.sh", "--deadline", str(int(time.time()) + 6000)],
            {"DRY_RUN": "1"}, cwd=str(pipeline_tree))
    assert r.returncode == 0, r.stdout + r.stderr
    out = r.stdout
    names = [ln.split()[1] for ln in out.splitlines() if ln.strip().startswith("T+")]
    assert names[-1] == "test_unet" and "test_unet_seed1" not in names, names   # nothing after the gap
    assert "STOP  at vlm_a_vt_ep6: not enough time" in out
    fin = [ln.strip() for ln in out.splitlines() if "session 2 finished" in ln]
    assert fin == ["session 2 finished; not run for time: vlm_a_vt_ep6 vlm_a_vt_ep3 zeroshot "
                   "zeroshot_warp detector_seed1 detector_seed2 unet_seed1 unet_seed2 "
                   "vlm_a_seed1_ep6 vlm_a_seed1_ep3 vlm_a_vt_seed1_ep6 vlm_a_vt_seed1_ep3 vlm_b_ep6 "
                   "vlm_b_ep3 vlm_c_ep6 vlm_c_ep3 detector_b100 "
                   "clips_prep clips:vlm_a clips:vlm_a_vt clips:detector clips:unet clips:zeroshot; "
                   "failed: none; not started: none"], fin
    r = run(["bash", "scripts/pipeline/run_session2.sh", "--deadline", "4102444800"],
            {"DRY_RUN": "1"}, cwd=str(pipeline_tree))
    assert ("session 2 finished; no job skipped for time; failed: none; not started: none"
            in r.stdout)


STUB = """#!/bin/bash
source "$(dirname "$0")/lib.sh"
"""


def test_final_status_names_failed_and_not_started_jobs(pipeline_tree, tmp_path):
    """A real (not dry) session with stub stages: unet_seed1 fails, the clip preparation fails."""
    t = pipeline_tree
    P = t / "scripts" / "pipeline"
    stubs = {
        "00_setup.sh": "touch run/markers/setup.done",
        "04_model.sh": "touch run/markers/model.done",
        "39_preflight.sh": ('echo \'{"pass": true, "status": "PREFLIGHT PASSED: stub"}\' '
                            '> run/out/preflight.json; touch run/markers/preflight.done'),
        "40_test_data.sh": "touch run/markers/test_data.done",
        "41_test_prep.sh": "touch run/markers/test_prep.done",
        "43_collect_test.sh": "true",
        "44_test_clips_prep.sh": "touch run/markers/test_clips_prep.failed; exit 1",
        "42_test_infer.sh": ('case "$1" in verify) touch run/markers/weights_verified.done;; '
                             'unet_seed1) touch run/markers/test_unet_seed1.failed; exit 1;; '
                             '*) touch "run/markers/test_${1/:/_}.done";; esac'),
    }
    for f, body in stubs.items():
        (P / f).write_text(STUB + body + "\n")
    (t / "PRESPEC.frozen").write_text("0" * 40 + "\n")
    (t / "PRESPEC.md").write_text("Status: FROZEN\n")
    # a manifest of the required arms and seed comparators with tiny files
    w = t / "run" / "weights"
    files = ["det_A_seed0/model_last.pt", "unet_seed0/model_last.pt", "unet_seed1/model_last.pt",
             "preflight_ref/vlm_a_ep3_val.jsonl", "preflight_ref/vlm_a_ep6_val.jsonl",
             "preflight_ref/det_A_seed0_val.jsonl", "preflight_ref/unet_seed0_val.jsonl"] + [
        f"vlm/{c}/checkpoint-1200/{x}" for c in ("vlm_a_seed0", "vlm_a_seed0_s2")
        for x in ("adapter_model.safetensors", "adapter_config.json")]
    import hashlib
    lines = []
    for f in files:
        (w / f).parent.mkdir(parents=True, exist_ok=True)
        (w / f).write_bytes(f.encode())
        lines.append(f"{hashlib.sha256(f.encode()).hexdigest()}  {f}\n")
    (t / "weights.sha256").write_text("".join(sorted(lines, key=lambda x: x.split()[1])))
    import time
    r = run(["bash", "scripts/pipeline/run_session2.sh", "--deadline", str(int(time.time()) + 36000)],
            {"FTH_UNSEAL_TEST": "1", "FTH_PY": sys.executable}, cwd=str(t))
    assert r.returncode == 0, r.stdout + r.stderr
    st = (t / "run" / "STATUS").read_text()
    assert ("session 2 finished; no job skipped for time; failed: unet_seed1 clips_prep; "
            "not started: clips:vlm_a clips:detector clips:unet clips:zeroshot") in st, st


def test_vlm_resume_guards(tmp_path):
    import vlm_infer as V
    p = tmp_path / "x.jsonl"
    p.write_text('{"a": 1}\n{"b": 2')                  # a partly written last line
    assert V.repair_torn_tail(str(p)) == len('{"b": 2')
    assert p.read_text() == '{"a": 1}\n'
    assert V.repair_torn_tail(str(p)) == 0
    with pytest.raises(SystemExit, match="no .*source.json"):
        V.check_source(str(p), "abc")                   # rows without a sidecar
    (tmp_path / "x.jsonl.source.json").write_text('{"adapter_sha256": "abc"}')
    assert V.check_source(str(p), "abc") == "abc"
    with pytest.raises(SystemExit, match="other|adapter"):
        V.check_source(str(p), "def")


def test_detector_and_unet_incomplete_files_are_discarded():
    src = open(os.path.join(PIPE, "42_test_infer.sh")).read()
    assert 'mv "$out" "$dd/"' in src and "discarded_incomplete" in src
    assert "rerunning $arm" in src
    sel = open(os.path.join(PIPE, "select_arms.py")).read()
    assert '"preds"' in sel                             # only preds/ is ever analyzed


def end_tree(pipeline_tree, arms):
    t = pipeline_tree
    (t / "PRESPEC.frozen").write_text("0" * 40 + "\n")
    (t / "PRESPEC.md").write_text("Status: FROZEN\n")
    (t / "scripts" / "pipeline" / "freeze_check.sh").write_text("exit 0\n")
    out = s2_folder(t / "run_s2" / "test", arms)
    return out


def test_first_analysis_needs_the_end_of_inference(pipeline_tree):
    t = pipeline_tree
    end_tree(t, ["unet", "detector"])                   # VLM-A missing
    env = {"FTH_UNSEAL_TEST": "1", "FTH_PY": sys.executable, "FTH_RUN_S2_ROOT": "run_s2",
           "FTH_ALLOW_MISSING_REQUIRED": "1"}
    r = run(["bash", "scripts/pipeline/50_analyze_test.sh"], env, cwd=str(t))
    assert r.returncode == 1 and "re-running with --inference-ended" in r.stdout, r.stdout
    assert "arms not run:" in r.stdout and "vlm_a_ep6" in r.stdout.split("arms not run:")[1]
    r = run(["bash", "scripts/pipeline/50_analyze_test.sh", "--inference-ended"], env, cwd=str(t))
    assert r.returncode == 1 and "cannot end before the required arms" in r.stdout
    assert not (t / "run_s2" / "INFERENCE_ENDED").exists()


def test_end_of_inference_is_recorded_once(pipeline_tree):
    t = pipeline_tree
    end_tree(t, ["unet", "detector", "vlm_a_ep3", "vlm_a_ep6"])
    env = {"FTH_UNSEAL_TEST": "1", "FTH_PY": sys.executable, "FTH_RUN_S2_ROOT": "run_s2"}
    r = run(["bash", "scripts/pipeline/50_analyze_test.sh", "--inference-ended"], env, cwd=str(t))
    ended = t / "run_s2" / "INFERENCE_ENDED"
    assert ended.exists(), r.stdout + r.stderr
    txt = ended.read_text()
    run_line = [ln for ln in txt.splitlines() if ln.startswith("arms_run=")][0]
    assert txt.startswith("ended_utc=")
    assert set(run_line.split("=", 1)[1].split()) == {"unet", "detector", "vlm_a_ep3", "vlm_a_ep6"}
    assert "arms_not_run=" in txt and "zeroshot" in txt.split("arms_not_run=")[1]
    assert "Append this line to PRESPEC.md section 8" in r.stdout
    # the recording run computes nothing: no analysis output
    assert r.returncode == 0 and "then run again without the flag" in r.stdout
    assert not (t / "results" / "test").exists()
    first = ended.read_text()
    r = run(["bash", "scripts/pipeline/50_analyze_test.sh", "--inference-ended"], env, cwd=str(t))
    assert r.returncode == 0 and "already marked as ended" in r.stdout
    r = run(["bash", "scripts/pipeline/50_analyze_test.sh"], env, cwd=str(t))   # the analysis
    assert "refusing" not in r.stdout and ended.read_text() == first


def test_arms_must_match_the_end_of_inference_record(pipeline_tree):
    t = pipeline_tree
    end_tree(t, ["unet", "detector", "vlm_a_ep3", "vlm_a_ep6", "zeroshot"])
    env = {"FTH_UNSEAL_TEST": "1", "FTH_PY": sys.executable, "FTH_RUN_S2_ROOT": "run_s2"}
    r = run(["bash", "scripts/pipeline/50_analyze_test.sh", "--inference-ended"], env, cwd=str(t))
    assert r.returncode == 0, r.stdout + r.stderr
    s2_folder(t / "run_s2" / "test_r2", ["unet_seed1"])          # inferred after the end
    r = run(["bash", "scripts/pipeline/50_analyze_test.sh"], env, cwd=str(t))
    assert r.returncode == 1 and "arms not in the end-of-inference record: unet_seed1" in r.stdout
    assert "arms recorded at the end of inference:" in r.stdout and "arms selected now:" in r.stdout
    r = run(["bash", "scripts/pipeline/50_analyze_test.sh", "--allow-arms-after-end"], env,
            cwd=str(t))
    assert "WARNING: arms not in the end-of-inference record (override --allow-arms-after-end): " \
        "unet_seed1" in r.stdout
    import shutil as _sh
    _sh.rmtree(t / "run_s2" / "test_r2")
    for f in ("zeroshot_test.jsonl",):                           # a recorded arm disappears
        os.remove(t / "run_s2" / "test" / "out" / "preds" / f)
    r = run(["bash", "scripts/pipeline/50_analyze_test.sh"], env, cwd=str(t))
    assert r.returncode == 1 and "missing now: zeroshot" in r.stdout


def test_analysis_refuses_while_a_session2_pod_is_active(pipeline_tree, tmp_path):
    t = pipeline_tree
    end_tree(t, ["unet", "detector", "vlm_a_ep3", "vlm_a_ep6"])
    st = tmp_path / "st"
    st.mkdir()
    (st / "session.env").write_text("SESSION=2\nPOD_ID=p1\nITEMS_LABEL=test_r2\n")
    env = {"FTH_UNSEAL_TEST": "1", "FTH_PY": sys.executable, "FTH_RUN_S2_ROOT": "run_s2",
           "FTH_OPS_STATE_DIR": str(st)}
    r = run(["bash", "scripts/pipeline/50_analyze_test.sh", "--inference-ended"], env, cwd=str(t))
    assert r.returncode == 1 and "a session-2 pod is still active" in r.stdout
    (st / "session.env").write_text("SESSION=2\nPOD_ID=p1\nREHEARSAL=1\n")     # a rehearsal: fine
    r = run(["bash", "scripts/pipeline/50_analyze_test.sh", "--inference-ended"], env, cwd=str(t))
    assert "still active" not in r.stdout


def test_resumed_session_runs_the_preflight_first(pipeline_tree):
    r = run(["bash", "scripts/pipeline/run_session2.sh", "--deadline", "4102444800", "--only",
             "unet_seed2"], {"DRY_RUN": "1"}, cwd=str(pipeline_tree))
    names = [ln.split()[1] for ln in r.stdout.splitlines() if ln.strip().startswith("T+")]
    assert names.index("preflight") < names.index("test_data") < names.index("test_unet_seed2")
    assert "test_vlm_a_ep6" not in names


def test_no_test_metric_on_the_pod_except_the_zero_shot_rule():
    """No session-2 stage compares a test prediction with a test reference, apart from the
    zero-shot rule (zs_vs_prior.py): the stages call no analysis code, and the Python entry
    points they call use no metric function (the U-Net's Dice only off the test split)."""
    stages = [f for f in os.listdir(PIPE) if f.startswith(("39_", "4", "run_session2"))
              and f.endswith(".sh")]
    txt = " ".join(open(os.path.join(PIPE, f)).read() for f in stages)
    for s in ("analyze.py", "check_gates.py", "analyze_cv.py", "fill_wording.py",
              "choose_main_recipe.py"):
        assert s not in txt, s
    assert "zs_vs_prior.py" in txt
    entry = sorted(set(re.findall(r"scripts/(?:pipeline/)?[a-z_0-9]+\.py", txt))
                   | {"scripts/vlm_infer.py"})           # through $VLM_INFER
    allowed = {"scripts/pipeline/zs_vs_prior.py",        # the zero-shot rule
               "scripts/pipeline/preflight_compare.py"}  # validation data only
    metric = re.compile(r"\b(iou|dice_per_label|mean_iou|f_mean|boot|r_sys|pearson)\s*\(|"
                        r"fth\.metrics|fth\.stats|from fth import (metrics|stats)")
    for path in entry:
        if path in allowed:
            continue
        src = open(os.path.join(REPO, path)).read()
        if path == "scripts/unet.py":                   # only `unet.py infer` runs in session 2
            src = src[src.index("def cmd_infer"):src.index("def cmd_ceiling")]
            assert 'None if test else dice_per_label(' in src
            src = src.replace("None if test else dice_per_label(", "")
        assert not metric.search(src), (path, metric.search(src).group(0))


def test_unet_inference_on_test_data_computes_no_dice(tmp_path):
    import torch
    from fth.seg import build_unet
    root = make_root(tmp_path / "c", ["patient9001"], ["patient9050"], test=["patient9101"],
                     test_files=True)
    env = {"FTH_UNSEAL_TEST": "1"}
    der, prep = tmp_path / "der", tmp_path / "prep"
    for cmd in (["build_index.py", "--root", root, "--split", "test", "--out",
                 str(der / "index_test.json"), "--workers", "1"],
                ["prep_data.py", "--root", root, "--split", "test", "--out", str(prep),
                 "--derived", str(der), "--index", str(der / "index_test.json"),
                 "--workers", "1"]):
        r = py(os.path.join(REPO, "scripts", cmd[0]), *cmd[1:], env_extra=env)
        assert r.returncode == 0, r.stderr
    ck = tmp_path / "u.pt"
    torch.save(build_unet().state_dict(), ck)
    for split in ("test", "val"):
        if split == "val":                       # the same arrays read as validation data
            for f in ("seg", "queries"):
                ext = "npz" if f == "seg" else "json"
                os.link(prep / f"{f}_test.{ext}", prep / f"{f}_val.{ext}")
        out = tmp_path / f"u_{split}.jsonl"
        r = py(os.path.join(REPO, "scripts", "unet.py"), "infer", "--ckpt", str(ck), "--prep",
               str(prep), "--split", split, "--out", str(out), "--device", "cpu", "--limit", "8",
               env_extra=env)
        assert r.returncode == 0, r.stderr
        summ = json.load(open(tmp_path / f"u_{split}_summary.json"))
        if split == "test":
            assert summ["dice_clean_288x384"] is None and "dice" not in r.stdout
        else:
            assert summ["dice_clean_288x384"] is not None   # validation: unchanged


def test_preflight_patients_in_list_order(tmp_path):
    root = make_root(tmp_path / "r", ["patient9001"], ["patient9052", "patient9050", "patient9051"])
    from fth.io import load_split
    assert load_split(root)["val"] == ["patient9052", "patient9050", "patient9051"]
    src = open(os.path.join(PIPE, "39_preflight.sh")).read()
    assert 'load_split(os.path.join(pf, "camus"))["val"][:n]' in src


def test_pod_state_check_needs_the_state_folder(pipeline_tree):
    t = pipeline_tree
    end_tree(t, ["unet", "detector", "vlm_a_ep3", "vlm_a_ep6"])
    env = {"FTH_UNSEAL_TEST": "1", "FTH_PY": sys.executable, "FTH_RUN_S2_ROOT": "run_s2",
           "FTH_OPS_STATE_DIR": ""}
    r = run(["bash", "scripts/pipeline/50_analyze_test.sh", "--inference-ended"], env, cwd=str(t))
    assert "pod-state check skipped (FTH_OPS_STATE_DIR not set)" in r.stdout
    private_dir = "/".join(("private", ""))       # spelled out so that this file stays clean
    assert private_dir not in open(os.path.join(PIPE, "50_analyze_test.sh")).read()



def test_gif_clip_rows_are_looked_up_in_every_results_folder():
    src = open(os.path.join(PIPE, "50_analyze_test.sh")).read()
    assert '"$PY" -I - "$OUT/metrics.json" "${dirs[@]}" <<' in src
    assert "for d in sys.argv[2:]:" in src


def test_vision_tower_second_seed_is_optional_plumbing():
    rows = {r[0]: r for r in (ln.rstrip("\n").split("\t") for ln in open(os.path.join(PIPE, "arms.tsv"))
                              if ln.strip() and not ln.startswith("#"))}
    assert rows["vlm_a_vt_seed1_ep3"][2:] == ["vlm/vlm_a_vt_seed1/checkpoint-1200",
                                              "vlm_a_vt_seed1_ep3", "no", "optional"]
    assert rows["vlm_a_vt_seed1_ep6"][2] == "vlm/vlm_a_vt_seed1_s2/checkpoint-1200"
    sys.path.insert(0, PIPE)
    import lf_runs
    r, base = lf_runs.RUNS["vlm_a_vt_seed1"], lf_runs.RUNS["vlm_a_vt"]
    assert r["seed"] == 1 and {k: v for k, v in r.items() if k != "seed"} == \
        {k: v for k, v in base.items() if k != "seed"}
    assert lf_runs.arm_name("vlm_a_vt_seed1", 3) == "vlm_a_vt_seed1_ep3"
    r = py(os.path.join(PIPE, "make_lf_configs.py"), "--check")
    assert r.returncode == 0, r.stdout + r.stderr
    s1 = open(os.path.join(PIPE, "run_session1.sh")).read()
    assert 'two_stage vlm_a_vt_seed1 "$EST_vtstage" "$EST_vtstage" "$EST_infer" "3" "6"' in s1
