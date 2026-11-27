"""scripts/make_gif.py with a second VLM box set (PRESPEC section 6: the boxes of VLM-A-vt may be
shown in addition to those of VLM-A, never instead), on a synthetic clip (no CAMUS data)."""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from helpers import REPO  # noqa: E402
from test_figures import es_first_clip  # noqa: E402
from fth import figures as F  # noqa: E402

sys.path.insert(0, os.path.join(REPO, "scripts"))
import make_gif as G  # noqa: E402

MAIN, VT = "VLM (main recipe)", "VLM (vision tower)"


def clip_files(tmp_path, seq, n=4):
    """n prediction files: the reference box of each frame, shrunk by k percent for file k."""
    T, H, W = seq["masks"].shape
    paths = []
    for k in range(n):
        p = tmp_path / f"arm{k}.jsonl"
        rows = []
        for i in range(T):
            ys, xs = np.nonzero(seq["masks"][i] == 1)
            b = [xs.min() / W, ys.min() / H, (xs.max() + 1) / W, (ys.max() + 1) / H]
            c = 1 - 0.04 * k
            rows.append(F.clip_row("p1", "4CH", i, [b[0], b[1], b[0] + (b[2] - b[0]) * c,
                                                    b[1] + (b[3] - b[1]) * c]))
        p.write_text("".join(json.dumps(r) + "\n" for r in rows))
        paths.append(str(p))
    return paths


def rgb(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


def test_four_series_render_with_distinct_colors_and_a_legend(tmp_path):
    seq = es_first_clip()
    f = clip_files(tmp_path, seq)
    models, colors, legend = G.arms_and_colors(
        [f"{MAIN}={f[0]}", f"Detector={f[2]}", f"U-Net={f[3]}"], f"{VT}={f[1]}", [], "p1", "4CH",
        seq["n_frames"])
    assert [lab for lab, _ in models] == [MAIN, VT, "Detector", "U-Net"]   # vt right after main
    assert legend is True
    assert len(set(colors.values())) == 4 and colors[VT] == F.VISION_TOWER_DARK
    assert colors[MAIN] == F.DARK["vlm"] and colors["U-Net"] == F.DARK["unet"]
    assert colors["Detector"] == F.DARK["detector"]
    out = str(tmp_path / "g" / "case.gif")
    frames, durs, info, step, n_colors, size = G.write_gif(
        seq, models, [0.3, 0.1, 0.7, 0.6], out, colors, legend=legend,
        caption=G.DEFAULT_CAPTION, width=360)
    assert set(info["traces"]) == {"reference", MAIN, VT, "Detector", "U-Net"}   # 4th trace
    assert all(np.isfinite(info["traces"][lab]).all() for lab in colors)
    assert step == 1 and size <= G.MAX_GIF_BYTES and os.path.getsize(out) == size
    from PIL import Image
    im = Image.open(out)
    assert im.n_frames == len(frames)
    first = np.asarray(im.convert("RGB"))
    present = {tuple(c) for c in first.reshape(-1, 3)}
    for lab, h in colors.items():                    # boxes, traces and legend in each color
        assert rgb(h) in present, lab
    # the legend row adds height; without the vision-tower run the layout is as before
    f2, _, _ = F.render_clip(seq, models, [0.3, 0.1, 0.7, 0.6], width_px=360, colors=colors)
    assert frames[0].shape[0] == f2[0].shape[0] + 20 and frames[0].shape[1] == 360


def test_the_vision_tower_run_is_never_shown_instead_of_the_main_recipe(tmp_path):
    seq = es_first_clip()
    f = clip_files(tmp_path, seq)
    for arms in ([f"Detector={f[2]}", f"U-Net={f[3]}"], [f"Zero-shot VLM={f[0]}"], []):
        with pytest.raises(SystemExit, match="in addition to the main recipe, never instead"):
            G.arms_and_colors(arms, f"{VT}={f[1]}", [], "p1", "4CH", seq["n_frames"])


def test_explicit_colors(tmp_path):
    seq = es_first_clip()
    f = clip_files(tmp_path, seq)
    arms = [f"{MAIN}={f[0]}", f"U-Net={f[3]}"]
    _, c, _ = G.arms_and_colors(arms, f"{VT}={f[1]}", [f"{VT}=#cc79a7"], "p1", "4CH",
                                seq["n_frames"])
    assert c[VT] == "#cc79a7"
    for bad, msg in (([f"{VT}={F.DARK['vlm']}"], "same color"), ([f"{VT}=violet"], "#rrggbb"),
                     ([f"{VT}=#ffffff"], "same color"), ([f"Detector=#123456"], "not shown")):
        with pytest.raises(SystemExit, match=msg):
            G.arms_and_colors(arms, f"{VT}={f[1]}", bad, "p1", "4CH", seq["n_frames"])


def test_calls_without_the_vision_tower_run_are_unchanged(tmp_path):
    seq = es_first_clip()
    f = clip_files(tmp_path, seq)
    models, colors, legend = G.arms_and_colors([f"Fine-tuned VLM={f[0]}", f"U-Net={f[3]}"], None,
                                               [], "p1", "4CH", seq["n_frames"])
    assert legend is False
    assert colors == F.assign_colors([(lab, lab) for lab, _ in models], dark=True)
    assert G.DEFAULT_CAPTION == "median case of the main recipe (rule in PRESPEC.md)"
    # the same frames as a direct render_clip call with those colors (the code path of before)
    a, _, _ = F.render_clip(seq, models, None, width_px=240, colors=colors)
    out = str(tmp_path / "c.gif")
    b, _, _, _, _, _ = G.write_gif(seq, models, None, out, colors, width=240)
    assert len(a) == len(b) and all((x == y).all() for x, y in zip(a, b))


def test_size_limit_check_still_runs(tmp_path):
    seq = es_first_clip()
    f = clip_files(tmp_path, seq)
    models, colors, legend = G.arms_and_colors([f"{MAIN}={f[0]}", f"U-Net={f[3]}"],
                                               f"{VT}={f[1]}", [], "p1", "4CH", seq["n_frames"])
    out = str(tmp_path / "s.gif")
    frames, durs, info, step, n_colors, size = G.write_gif(
        seq, models, None, out, colors, legend=legend, width=240, max_bytes=1)
    assert (step, n_colors) == (3, 24) and size > 1          # every fallback tried, then reported
    assert info["shown"] == F.subsample(info["order"], 3)
    frames, durs, info, step, n_colors, size = G.write_gif(
        seq, models, None, out, colors, legend=legend, width=240)
    assert (step, n_colors) == (1, 48) and size <= G.MAX_GIF_BYTES
