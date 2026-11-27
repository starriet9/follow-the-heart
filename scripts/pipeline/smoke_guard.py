"""Optional smoke-run guard: stop before the long run if the measured speed or memory is over a
limit. Usage: smoke_guard.py SMOKE_JSON [--max-s-per-step X] [--max-peak-gb Y] --status FILE
Empty or absent limits mean no check (exit 0). The peak is the larger of nvidia-smi's used memory
(whole GPU, MiB -> GB) and torch.cuda.max_memory_reserved of the training process. On a breach
writes one line to FILE and exits 1."""
import argparse
import json
import sys


def verdict(smoke, max_sps=None, max_gb=None):
    sps = smoke.get("s_per_step")
    peaks = []
    if smoke.get("peak_gpu_memory_mib"):
        peaks.append(smoke["peak_gpu_memory_mib"] / 1024)
    tp = smoke.get("torch_peak") or {}
    if tp.get("max_memory_reserved_gb"):
        peaks.append(tp["max_memory_reserved_gb"])
    peak = max(peaks) if peaks else None
    bad = []
    if max_sps is not None and sps is not None and sps > max_sps:
        bad.append(f"s/step {sps:.2f} > limit {max_sps:.2f}")
    if max_gb is not None and peak is not None and peak > max_gb:
        bad.append(f"peak GPU memory {peak:.1f} GB > limit {max_gb:.1f} GB")
    if max_gb is not None and peak is None:
        bad.append("peak GPU memory not measured (limit set)")
    msg = (f"SMOKE GUARD STOP: {'; '.join(bad)} (measured s/step {sps}, peak "
           f"{'n/a' if peak is None else f'{peak:.1f} GB'}); long run not started, pod left "
           f"for the launcher to delete") if bad else None
    return msg, sps, peak


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("smoke")
    ap.add_argument("--max-s-per-step", default="")
    ap.add_argument("--max-peak-gb", default="")
    ap.add_argument("--status", required=True)
    a = ap.parse_args()
    lim = lambda x: float(x) if x not in (None, "") else None  # noqa: E731
    msg, sps, peak = verdict(json.load(open(a.smoke)), lim(a.max_s_per_step), lim(a.max_peak_gb))
    if msg:
        open(a.status, "w").write(msg + "\n")
        print(msg)
        sys.exit(1)
    print(f"smoke guard: ok (s/step {sps}, peak {peak})")


if __name__ == "__main__":
    main()
