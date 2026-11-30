"""Render one CAMUS clip from ED to ES and back with the model boxes (SPEC section 7).

Usage (from the repository root):
    # the two-recipe clips of the README (VLM-A left, VLM-A-vt right, travel of the bottom edge below);
    # the case is selected in code: 'median' = the GIF rule of PRESPEC section 6 (checked against
    # results/test/metrics.json), 'lowest' = the eligible view with the lowest VLM-A ratio (selected
    # after the results); writes the GIF, its first frame (end state) as PNG and figures/cases.json;
    # the printed numbers come through the analysis path and posthoc/clip_jitter; reads the test
    # session's outputs and the reader's CAMUS copy, so the caller sets FTH_UNSEAL_TEST=1; no model is run
    FTH_UNSEAL_TEST=1 .venv/bin/python -I scripts/make_gif.py --two-recipes median \
        [--results-dir data/reproduce/test/out] [--root data/camus] [--out figures/clip_median_case.gif]
    FTH_UNSEAL_TEST=1 .venv/bin/python -I scripts/make_gif.py --two-recipes lowest \
        [--out figures/clip_two_recipes.gif]
    # the e-mail version (600 px wide, with the title, at most 1 MB) and its end state at twice the size
    FTH_UNSEAL_TEST=1 .venv/bin/python -I scripts/make_gif.py --two-recipes lowest --mail \
        [--out figures/clip_mail.gif]

    # GIF (ED -> ES -> ED loop) with a trace of LV box area
    .venv/bin/python -I scripts/make_gif.py --clip patient0200_4CH \
        --arm "Fine-tuned VLM=preds/vlm_a_clip.jsonl" --arm "U-Net=preds/unet_clip.jsonl" \
        --prior results/prior_train.json --out figures/case.gif \
        [--caption TEXT] [--banner TEXT] [--still-frames DIR]

    # the same with the vision-tower run in addition (never instead: the main recipe's --arm,
    # a label naming the VLM, is required), optional explicit colors per arm (#rrggbb)
    .venv/bin/python -I scripts/make_gif.py --clip patient0200_4CH \
        --arm "VLM (main recipe)=preds/clips_vlm_a_test.jsonl" \
        --arm-vt "VLM (vision tower)=preds/clips_vlm_a_vt_test.jsonl" \
        --arm "Detector=preds/clips_detector_test.jsonl" --arm "U-Net=preds/clips_unet_test.jsonl" \
        [--color "VLM (vision tower)=#b07ef0"] --prior results/prior_train.json --out figures/case.gif

    # 3-frame strip (ED / mid / ES) for a PDF, instead of the GIF
    .venv/bin/python -I scripts/make_gif.py --clip ... --arm ... --prior ... \
        --stills figures/case_stills.png

    # synthetic boxes for a rendering test (no model involved); prints the written files
    .venv/bin/python -I scripts/make_gif.py --write-synthetic data/derived/clip_synthetic \
        [--clip patient0200_4CH]

The default caption is "median case of the main recipe (rule in PRESPEC.md)"; the box tags (or,
with the vision-tower run, a legend row) name each arm shown. Display code (PRESPEC section 1):
it computes no reported number.

Prediction rows follow the contract with qid "<pid>_<view>_f<NN>|lv|clip", phase "f<NN>",
cond "clip" (NN = 0-based index in the stored half-sequence) and normalized box_norm. A frame
without a box draws no box and breaks the trace. The direction ED -> ES is taken from the .cfg
ED/ES indices (fth.io.load_half_sequence); a clip whose indices disagree with its frames
(lv_area_consistent False) is refused. Frames are shown in display orientation (apex up, no
left-right flip). Without --clip, --write-synthetic picks the first validation patient in list
order whose A4C ImageQuality is Good.
"""
import argparse
import json
import os

from fth import figures as F
from fth.boxes import tight_box
from fth.io import DEFAULT_ROOT, load_cfg, load_half_sequence, load_split

MAX_GIF_BYTES = 1_000_000
DEFAULT_CAPTION = "median case of the main recipe (rule in PRESPEC.md)"


def parse_clip(clip):
    pid, view = clip.rsplit("_", 1)
    if view not in ("2CH", "4CH"):
        raise SystemExit(f"--clip must look like patient0200_4CH, got {clip!r}")
    return pid, view


def first_good_a4c(root):
    for pid in load_split(root)["val"]:
        if load_cfg(root, pid, "4CH").get("ImageQuality") == "Good":
            return pid
    raise SystemExit("no validation patient with a Good A4C view")


def write_synthetic(root, out_dir, pid, view):
    """Model 1 = the reference box of every frame; model 2 follows half of the change from the
    ED reference box (edge = ED edge + 0.5 x (reference edge - ED edge))."""
    seq = load_half_sequence(root, pid, view, want_img=False)
    F.check_clip(seq)
    masks = seq["masks"]
    T, H, W = masks.shape
    ref = {}
    for i in range(T):
        b = tight_box(masks[i] == 1)
        ref[i] = None if b is None else [b[0] / W, b[1] / H, b[2] / W, b[3] / H]
    ed = ref[seq["ed_idx"]]
    os.makedirs(out_dir, exist_ok=True)
    paths = {}
    for name, fn in (("model1_reference", lambda b: b),
                     ("model2_half", lambda b: [e + 0.5 * (x - e) for e, x in zip(ed, b)])):
        p = os.path.join(out_dir, f"{pid}_{view}_{name}.jsonl")
        with open(p, "w") as f:
            for i in range(T):
                box = None if ref[i] is None else fn(ref[i])
                f.write(json.dumps(F.clip_row(pid, view, i, box)) + "\n")
        paths[name] = p
    return paths


def parse_pairs(specs, what):
    out = []
    for spec in specs:
        if "=" not in spec:
            raise SystemExit(f"{what} must look like 'Label=VALUE', got {spec!r}")
        lab, val = spec.split("=", 1)
        out.append((lab.strip(), val.strip()))
    return out


def arms_and_colors(arm_specs, vt_spec, color_specs, pid, view, T):
    """Read the clip predictions of every arm; returns (models [(label, boxes)], colors, legend).

    The vision-tower run (vt_spec) is shown only in addition to the main recipe (PRESPEC
    section 6): an --arm whose label names the VLM (fth.figures.infer_role 'vlm') is required,
    and the vision-tower boxes come right after it. legend is True when the run is shown."""
    arms = parse_pairs(arm_specs, "--arm")
    vt = parse_pairs([vt_spec], "--arm-vt")[0] if vt_spec else None
    mains = [i for i, (lab, _) in enumerate(arms) if F.infer_role(lab) == "vlm"]
    if vt is not None:
        if not mains:
            raise SystemExit("refusing: the vision-tower run is shown only in addition to the "
                             "main recipe, never instead (PRESPEC section 6); add the main "
                             "recipe's --arm (a label naming the VLM)")
        arms.insert(mains[0] + 1, vt)
    labels = [lab for lab, _ in arms]
    if len(set(labels)) != len(labels):
        raise SystemExit(f"arm labels must be distinct: {labels}")
    models = [(lab, F.read_clip_predictions(path, pid, view, T)) for lab, path in arms]
    try:
        colors = F.gif_colors(labels, vision_tower=vt[0] if vt else None,
                              overrides=dict(parse_pairs(color_specs, "--color")))
    except ValueError as e:
        raise SystemExit(f"refusing: {e}")
    return models, colors, vt is not None


def write_gif(seq, models, prior, out, colors, legend=False, banner=None, caption=None,
              width=480, frame_ms=80, total_ms=6000, max_bytes=MAX_GIF_BYTES):
    """The size loop: the smallest change first (full frame rate with fewer colors, then every
    2nd frame, ...) until the GIF is at most max_bytes. Returns (frames, durs, info, step,
    n_colors, size)."""
    fixed = list(F.GIF_FIXED) + list(colors.values())
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    for step in (1, 2, 3):
        frames, durs, info = F.render_clip(seq, models, prior, banner=banner,
                                           caption=caption, width_px=width, colors=colors,
                                           frame_ms=frame_ms, total_ms=total_ms, step=step,
                                           legend=legend)
        for n_colors in (48, 32, 24):
            F.save_gif(frames, durs, out, n_colors=n_colors, fixed_colors=fixed)
            size = os.path.getsize(out)
            if size <= max_bytes:
                break
        if size <= max_bytes:
            break
    return frames, durs, info, step, n_colors, size


def two_recipes(a):
    """The clip of the two recipes for the case selected in code: the page version (no title line; the page carries
    the title) or, with --mail, the e-mail version (600 px wide, with the title) and its end state at twice the size.
    Every printed number comes through the analysis path or posthoc/clip_jitter (fth.figures.clip_view_numbers)."""
    AN, data, arms, an = F.load_test_analysis(a.results_dir, a.root)
    sel = F.select_cases(AN, an, F.load_gif_case())
    cases_json = a.cases_json or os.path.join(os.path.dirname(a.out) or ".", "cases.json")
    os.makedirs(os.path.dirname(cases_json) or ".", exist_ok=True)
    json.dump(sel, open(cases_json, "w"), indent=1)
    c = sel[a.two_recipes]
    clip = F.clip_inputs(a.results_dir, data.root, c["pid"], c["view"])
    nv = F.clip_view_numbers(data, arms, c["pid"], c["view"], c, a.jitter_csv)
    fill = dict(n=sel["n_eligible"], n_patients=F.load_n_test_patients())
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    png = os.path.splitext(a.out)[0] + ".png"
    if a.mail:
        pick = F.CLIP_MAIL_PICK[a.two_recipes].format(**fill)
        seq = F.mail_clip_frames(clip, nv, pick, scale=1.0)
        w, h = F.save_mail_gif(seq, a.out)
        F.mail_clip_frames(clip, nv, pick, scale=2.0)[0].save(png)      # the end state at twice the size
    else:
        seq = F.two_recipe_clip_frames(clip, nv, F.CLIP_PICK[a.two_recipes].format(**fill), title=a.title)
        w, h = F.save_two_recipe_gif(seq, a.out)
        seq[0].save(png)
    print(f"wrote {a.out}: {w}x{h} px, {len(seq)} frames, {os.path.getsize(a.out) / 1e6:.3f} MB; "
          f"{png} (end state); {cases_json}; case {c['pid']} {c['view']} ({a.two_recipes})")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--clip", default=None, help="<pid>_<view>, e.g. patient0200_4CH")
    ap.add_argument("--arm", action="append", default=[], help="'Label=predictions.jsonl'")
    ap.add_argument("--arm-vt", default=None,
                    help="'Label=predictions.jsonl' of the vision-tower run, shown in addition "
                         "to the main recipe (whose --arm is then required)")
    ap.add_argument("--color", action="append", default=[], help="'Label=#rrggbb' (optional)")
    ap.add_argument("--prior", default="results/prior_train.json")
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--out", default=None, help="output GIF")
    ap.add_argument("--banner", default=None, help="highlighted line at the top of the image")
    ap.add_argument("--caption", default=None, help="caption line above the frame")
    ap.add_argument("--still-frames", default=None,
                    help="also write the ED, mid and ES GIF frames as PNG into this folder")
    ap.add_argument("--stills", default=None, help="write a 3-frame PNG strip instead")
    ap.add_argument("--width", type=int, default=480)
    ap.add_argument("--frame-ms", type=int, default=80, help="ms per frame (80 = 12.5 fps)")
    ap.add_argument("--total-ms", type=int, default=6000,
                    help="target loop length; ED and ES are held to reach it")
    ap.add_argument("--write-synthetic", default=None, metavar="DIR")
    ap.add_argument("--two-recipes", choices=("median", "lowest"), default=None,
                    help="the two-recipe clip of the README for the case selected in code")
    ap.add_argument("--results-dir", default="data/reproduce/test/out",
                    help="(--two-recipes) the test session's output folder")
    ap.add_argument("--cases-json", default=None,
                    help="(--two-recipes) where to write the case selection (default: cases.json "
                         "beside --out)")
    ap.add_argument("--jitter-csv", default="posthoc/clip_jitter/results/clip_jitter_per_clip.csv",
                    help="(--two-recipes) the per-clip jitter of posthoc/clip_jitter")
    ap.add_argument("--mail", action="store_true", help="(--two-recipes) the e-mail version, 600 px wide")
    ap.add_argument("--title", action="store_true", help="(--two-recipes) draw the title line in the page version")
    a = ap.parse_args()
    if a.two_recipes:
        a.out = a.out or ("figures/clip_mail.gif" if a.mail else {"median": "figures/clip_median_case.gif",
                                                                   "lowest": "figures/clip_two_recipes.gif"}[a.two_recipes])
        a.root = a.root if a.root != DEFAULT_ROOT else None
        two_recipes(a)
        return

    if a.write_synthetic:
        pid, view = parse_clip(a.clip) if a.clip else (first_good_a4c(a.root), "4CH")
        for name, p in write_synthetic(a.root, a.write_synthetic, pid, view).items():
            print(f"wrote {p} ({name})")
        return
    if not a.clip or not a.arm:
        raise SystemExit("--clip and at least one --arm are required")
    pid, view = parse_clip(a.clip)
    seq = load_half_sequence(a.root, pid, view)
    F.check_clip(seq)
    T = seq["n_frames"]
    models, colors, legend = arms_and_colors(a.arm, a.arm_vt, a.color, pid, view, T)
    prior = json.load(open(a.prior))["prior_normalized_boxes_train"][f"{view}/lv"]
    caption = a.caption or DEFAULT_CAPTION
    if a.stills:
        os.makedirs(os.path.dirname(a.stills) or ".", exist_ok=True)
        res = F.render_stills(seq, models, prior, a.stills, colors=colors, caption=caption,
                              banner=a.banner)
        print(f"wrote {a.stills} ({os.path.getsize(a.stills) / 1024:.0f} KB), frames "
              f"{[(n, i) for n, i in res['picks']]}")
        return
    if not a.out:
        raise SystemExit("--out (GIF) or --stills is required")
    frames, durs, info, step, n_colors, size = write_gif(
        seq, models, prior, a.out, colors, legend=legend, banner=a.banner, caption=caption,
        width=a.width, frame_ms=a.frame_ms, total_ms=a.total_ms)
    h, w = frames[0].shape[:2]
    print(f"wrote {a.out}: {w}x{h} px, {len(frames)} frames (every {step}. stored frame), "
          f"{sum(durs) / 1000:.1f} s per loop ({a.frame_ms} ms per frame, ED/ES held "
          f"{info['hold_ms']} ms), {n_colors} colors, {size / 1024:.0f} KB"
          + ("" if size <= MAX_GIF_BYTES else " (ABOVE the 1 MB target)"))
    print(f"shown stored indices ED->ES: {info['shown']}")
    if a.still_frames:
        from PIL import Image
        os.makedirs(a.still_frames, exist_ok=True)
        stem = os.path.splitext(os.path.basename(a.out))[0]
        shown = info["shown"]
        for name, idx in (("ED", shown[0]), ("mid", shown[len(shown) // 2]), ("ES", shown[-1])):
            k = info["loop"].index(idx)
            p = os.path.join(a.still_frames, f"{stem}_{name}.png")
            Image.fromarray(frames[k]).save(p, optimize=True)
            print(f"wrote {p}")


if __name__ == "__main__":
    main()
