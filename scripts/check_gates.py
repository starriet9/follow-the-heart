"""Print PASS/FAIL for each validation gate of PRESPEC section 4 from an analysis metrics.json.

Usage (from the repository root):
    .venv/bin/python -I scripts/check_gates.py results/<name>/metrics.json \
        [--w0 results/w0_gate.json] [--main-recipe results/main_recipe.json]
        [--alias vlm_a=<arm>] ...
The tuned-VLM role is VLM-A seed 0 at the main training length (vlm_a_ep3 or vlm_a_ep6).

Gates (point estimates on the validation split):
- W0 walls: both segments exist in >= 98% of frames and the reference box center is on the
  myocardial mask for >= 95% of boxes (read from the W0 file); the human check of 20 overlays
  is reported as MANUAL and must be recorded separately.
- Tuned VLM parse rate: >= 98% of the arm's validation queries (all conditions) give a box.
- U-Net: mean box IoU over LV and LA (frames pooled) >= 0.80.
- Detector: mean box IoU over LV and LA (frames pooled) >= 0.75.
- Measure works: U-Net R_sys (centered, LV) >= 0.7 and R_warp (LV, x1.10) >= 0.7.
Exit code 1 if any gate fails or cannot be evaluated (missing arm or file).
"""
import argparse
import json
import os
import sys

from fth.compat import load_json

PARSE_MIN, UNET_IOU_MIN, DET_IOU_MIN, MEASURE_MIN = 0.98, 0.80, 0.75, 0.70
W0_EXIST_MIN, W0_CENTER_MIN = 0.98, 0.95


def pooled_iou(m, arm, structs=("lv", "la")):
    L = m["localization"].get(arm)
    if not L or any(s not in L for s in structs):
        return None
    num = sum(L[s]["mean_iou"]["est"] * L[s]["n_frames"] for s in structs)
    return num / sum(L[s]["n_frames"] for s in structs)


def resp_value(g, key):
    """Point estimate of a gated responsiveness entry (None if absent or not interpretable)."""
    if not g or not g.get("interpretable"):
        return None
    v = g.get(key)
    return None if v is None else v["est"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("metrics")
    ap.add_argument("--w0", default="results/w0_gate.json")
    ap.add_argument("--alias", action="append", default=[], metavar="ROLE=ARM",
                    help="map a gate role (vlm_a, unet, detector) to an arm name")
    ap.add_argument("--main-recipe", default="results/main_recipe.json",
                    help="main training length (choose_main_recipe.py); the vlm_a role is "
                         "vlm_a_ep<main_epochs> unless given by --alias")
    a = ap.parse_args()
    m = load_json(a.metrics)   # accepts the British keys of earlier outputs
    vlm_a = "vlm_a"
    if os.path.isfile(a.main_recipe):
        vlm_a = f"vlm_a_ep{int(json.load(open(a.main_recipe))['main_epochs'])}"
    elif not any(x.startswith("vlm_a=") for x in a.alias):
        print(f"note: {a.main_recipe} not found and no --alias vlm_a=...; using arm 'vlm_a'")
    role = {"vlm_a": vlm_a, "unet": "unet", "detector": "detector"}
    for spec in a.alias:
        k, v = spec.split("=", 1)
        role[k] = v
    results = []

    def report(name, value, ok, detail=""):
        status = "PASS" if ok is True else ("FAIL" if ok is False else ok)
        val = "n/a" if value is None else (f"{value:.4f}" if isinstance(value, float) else value)
        results.append(status)
        print(f"{status:6s} {name}: {val} {detail}".rstrip())

    # W0
    if os.path.exists(a.w0):
        w = load_json(a.w0)
        ea, cb = w["criterion_a"]["value"], w["criterion_b"]["value"]
        report("W0 walls: both segments exist", ea, ea >= W0_EXIST_MIN, f"(>= {W0_EXIST_MIN})")
        report("W0 walls: reference center on mask", cb, cb >= W0_CENTER_MIN,
               f"(>= {W0_CENTER_MIN})")
        hc = w.get("criterion_c", {}).get("pass")
        print(f"{'MANUAL':6s} W0 walls: human check of 20 overlays: "
              f"{'recorded pass' if hc is True else ('recorded FAIL' if hc is False else 'not recorded')}")
        if hc is False:
            results.append("FAIL")
    else:
        report("W0 walls", None, False, "(W0 file not found)")

    # parse rate
    q = m.get("queries", {}).get(role["vlm_a"])
    pr = q["all"]["rate_box"] if q else None
    report(f"Tuned VLM parse rate [{role['vlm_a']}]", pr,
           False if pr is None else pr >= PARSE_MIN, f"(>= {PARSE_MIN}; all queries)")

    for r, thr, label in (("unet", UNET_IOU_MIN, "U-Net"), ("detector", DET_IOU_MIN, "Detector")):
        v = pooled_iou(m, role[r])
        report(f"{label} mean box IoU over LV and LA [{role[r]}]", v,
               False if v is None else v >= thr, f"(>= {thr})")

    u = role["unet"]
    rc = resp_value(m.get("responsiveness", {}).get(u, {}).get("lv"), "centered")
    rw = resp_value(m.get("warp", {}).get(u, {}).get("lv", {}).get("110"), "ratio_uncentered")
    report(f"Measure works: U-Net R_sys centered LV [{u}]", rc,
           False if rc is None else rc >= MEASURE_MIN, f"(>= {MEASURE_MIN})")
    report(f"Measure works: U-Net R_warp LV x1.10 [{u}]", rw,
           False if rw is None else rw >= MEASURE_MIN, f"(>= {MEASURE_MIN})")
    n_fail = sum(s == "FAIL" for s in results)
    print(f"{'ALL GATES PASS' if n_fail == 0 else f'{n_fail} gate(s) FAIL'} "
          f"(split: {m.get('meta', {}).get('split')})")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
