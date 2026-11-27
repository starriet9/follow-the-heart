"""Summarize a LLaMA-Factory smoke run: s/step, projected time, loss decrease (exit 1 if not).

Usage: smoke_report.py TRAINER_LOG_JSONL [--steps-full 1200] [--out JSON] [--s-per-step-out TXT]
           [--gpu-mem-log NVIDIA_SMI_SAMPLES]
s/step is measured between the 5th and the last logged step (excludes start-up). The loss
decreases if the mean of the last five logged losses is below the mean of the first five.
"""
import argparse
import json
import os
import sys


def secs(s):
    parts = [int(x) for x in s.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0)
    h, m, x = parts[-3:]
    return h * 3600 + m * 60 + x


def summarize(rows, steps_full):
    rows = [r for r in rows if "current_steps" in r and "elapsed_time" in r]
    losses = [r["loss"] for r in rows if "loss" in r]
    a = min(rows, key=lambda r: abs(r["current_steps"] - 5))
    b = rows[-1]
    sps = (secs(b["elapsed_time"]) - secs(a["elapsed_time"])) / max(
        1, b["current_steps"] - a["current_steps"])
    first, last = losses[:5], losses[-5:]
    dec = bool(losses) and sum(last) / len(last) < sum(first) / len(first)
    return {"steps": b["current_steps"], "s_per_step": sps,
            "measured_between_steps": [a["current_steps"], b["current_steps"]],
            "loss_first5_mean": sum(first) / max(1, len(first)),
            "loss_last5_mean": sum(last) / max(1, len(last)), "loss_decreases": dec,
            "projected_hours_full_run": sps * steps_full / 3600, "steps_full": steps_full}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("log")
    ap.add_argument("--steps-full", type=int, default=1200)
    ap.add_argument("--out", default=None)
    ap.add_argument("--s-per-step-out", default=None)
    ap.add_argument("--torch-mem", default=None, help="JSON written by lf_train.py")
    ap.add_argument("--gpu-mem-log", default=None,
                    help="nvidia-smi memory.used samples (MiB, one per line)")
    a = ap.parse_args()
    rows = [json.loads(x) for x in open(a.log) if x.strip()]
    s = summarize(rows, a.steps_full)
    if a.gpu_mem_log:
        vals = [float(x.split(",")[0]) for x in open(a.gpu_mem_log) if x.strip()
                and x.strip().split(",")[0].replace(".", "", 1).isdigit()]
        s["peak_gpu_memory_mib"] = max(vals) if vals else None
        s["gpu_memory_samples"] = len(vals)
    if a.torch_mem and os.path.isfile(a.torch_mem):
        s["torch_peak"] = json.load(open(a.torch_mem))
    print(json.dumps(s, indent=1))
    if a.out:
        json.dump(s, open(a.out, "w"), indent=1)
    if a.s_per_step_out:
        open(a.s_per_step_out, "w").write(f"{s['s_per_step']:.3f}\n")
    if not s["loss_decreases"]:
        print("ABORT: the smoke-run loss does not decrease")
        sys.exit(1)


if __name__ == "__main__":
    main()
