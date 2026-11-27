"""Summarize a finished LLaMA-Factory LoRA run and hash its checkpoints.

Usage: run_summary.py RUN_DIR [--expect-steps 1200] [--expect-checkpoints 400 800 1200] --out DIR
Copies trainer_log.jsonl, train_results.json, adapter_config.json to DIR, writes DIR/summary.json
(steps, s/step, final loss, checkpoints with the sha256 of their adapter weights) and exits 1 if
the step count or a checkpoint is missing.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys



def secs(s):
    """'H:MM:SS' (LLaMA-Factory elapsed_time) -> seconds."""
    parts = [int(x) for x in s.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0)
    h, m, x = parts[-3:]
    return h * 3600 + m * 60 + x


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run")
    ap.add_argument("--expect-steps", type=int, default=None)
    ap.add_argument("--expect-checkpoints", type=int, nargs="*", default=[])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for f in ("trainer_log.jsonl", "train_results.json", "adapter_config.json"):
        if os.path.isfile(os.path.join(a.run, f)):
            shutil.copy(os.path.join(a.run, f), os.path.join(a.out, f))
    rows = [json.loads(x) for x in open(os.path.join(a.run, "trainer_log.jsonl")) if x.strip()]
    rows = [r for r in rows if "current_steps" in r]
    losses = [r["loss"] for r in rows if "loss" in r]
    last = rows[-1]
    cks = {}
    for d in sorted(os.listdir(a.run)):
        p = os.path.join(a.run, d, "adapter_model.safetensors")
        if d.startswith("checkpoint-") and os.path.isfile(p):
            cks[int(d.split("-")[1])] = sha256(p)
    summ = {"run": os.path.basename(os.path.normpath(a.run)), "steps": last["current_steps"],
            "total_steps": last.get("total_steps"), "seconds": secs(last["elapsed_time"]),
            "s_per_step": secs(last["elapsed_time"]) / max(1, last["current_steps"]),
            "loss_first": losses[0] if losses else None, "loss_last": losses[-1] if losses else None,
            "checkpoints_sha256": {str(k): v for k, v in sorted(cks.items())}}
    json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))
    errs = []
    if a.expect_steps and summ["steps"] != a.expect_steps:
        errs.append(f"steps {summ['steps']} != {a.expect_steps}")
    errs += [f"checkpoint-{c} missing" for c in a.expect_checkpoints if c not in cks]
    for e in errs:
        print("ERROR", e)
    sys.exit(1 if errs else 0)


if __name__ == "__main__":
    main()
