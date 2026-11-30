"""Figures and the GIF of SPEC section 7, rendered from metrics.json and prediction files.

Everything here is data in, picture out: the numbers come from scripts/analyze.py (metrics.json)
or from contract prediction files, never from this module. Each figure function returns the data
it actually drew, so tests can assert what is (and is not) on the page.

Color follows the model everywhere (figures and GIF):
  fine-tuned VLM = blue, U-Net = orange, detector = aqua (the three categorical slots that pass
  the all-pairs color-vision check), zero-shot VLM and earlier VLM checkpoints = lighter steps
  of the VLM blue, image-blind prior = gray. Figures use the light-surface steps; the GIF (dark
  ultrasound background) uses the same hues stepped for a dark surface. In the GIF the
  vision-tower run (shown only in addition to the main recipe, PRESPEC section 6) is violet.
"""
import json
import math
import os
import re

import numpy as np

from .boxes import tight_box
from .viz import CAMUS_CREDIT

# ------------------------------------------------------------------ palette and ink
LIGHT = {"vlm": "#2a78d6", "unet": "#eb6834", "detector": "#1baf7a"}
DARK = {"vlm": "#3987e5", "unet": "#d95926", "detector": "#199e70"}
SLOT_ORDER = ("vlm", "unet", "detector")
# blue ramp (light surface), used for the zero-shot VLM and for VLM checkpoints
BLUE_RAMP = {250: "#86b6ef", 300: "#6da7ec", 350: "#5598e7", 400: "#3987e5", 450: "#2a78d6",
             500: "#256abf", 550: "#1c5cab", 600: "#184f95", 650: "#104281"}
ZEROSHOT_LIGHT, ZEROSHOT_DARK = BLUE_RAMP[250], BLUE_RAMP[300]
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SURFACE = "#ffffff"
PRIOR_GRAY = "#6f6e69"
PRIOR_GRAY_DARK = "#b5b4ad"
VISION_TOWER_DARK = "#b07ef0"   # GIF only: the VLM vision-tower run, next to the main-recipe blue

CREDIT_FIG = CAMUS_CREDIT.split(";")[0] + "; resized, boxes overlaid"
CONTOUR_NOTE = ("White line: the dataset's LV contour (expert at ED and ES;\n"
                "intermediate frames of undocumented provenance).")


def setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": AXIS,
        "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
        "svg.fonttype": "none", "pdf.fonttype": 42})
    return plt


def infer_role(*names):
    """'zeroshot' | 'vlm' | 'unet' | 'detector' | None from an arm label and/or metrics key."""
    s = " ".join(n for n in names if n).lower()
    if "zero" in s:
        return "zeroshot"
    if "u-net" in s or "unet" in s:
        return "unet"
    if "detector" in s or "faster" in s or re.search(r"\bdet\b", s):
        return "detector"
    if "vlm" in s or "lora" in s or "qwen" in s:
        return "vlm"
    return None


def assign_colors(arms, dark=False, overrides=None):
    """{label: hex} for arms [(label, key), ...]; roles by name, unknown arms take free slots."""
    pal = DARK if dark else LIGHT
    overrides = overrides or {}
    out, used = {}, set()
    roles = {lab: infer_role(lab, key) for lab, key in arms}
    for lab, _ in arms:
        r = roles[lab]
        if lab in overrides:
            out[lab] = overrides[lab]
        elif r == "zeroshot":
            out[lab] = ZEROSHOT_DARK if dark else ZEROSHOT_LIGHT
        elif r in pal and r not in used:
            out[lab] = pal[r]
            used.add(r)
    free = [r for r in SLOT_ORDER if r not in used]
    for lab, _ in arms:
        if lab not in out:
            if not free:
                raise ValueError("more than three unrelated arms: give explicit colors")
            out[lab] = pal[free.pop(0)]
    return out


def gif_colors(labels, vision_tower=None, overrides=None):
    """{label: hex} for the GIF (dark surface). The arms other than the vision-tower run take
    assign_colors exactly as before; the vision-tower run (label vision_tower) takes
    VISION_TOWER_DARK; overrides {label: hex} win. Refuses colors that are not distinct (among
    the arms, or equal to the white reference or the prior gray)."""
    overrides = overrides or {}
    unknown = sorted(set(overrides) - set(labels))
    if unknown:
        raise ValueError(f"color given for an arm that is not shown: {unknown}")
    if vision_tower is not None and vision_tower not in labels:
        raise ValueError(f"vision-tower arm {vision_tower!r} is not among the arms")
    rest = [lab for lab in labels if lab != vision_tower]
    colors = assign_colors([(lab, lab) for lab in rest], dark=True, overrides=overrides)
    if vision_tower is not None:
        colors[vision_tower] = overrides.get(vision_tower, VISION_TOWER_DARK)
    colors = {lab: colors[lab] for lab in labels}
    seen = {"#ffffff": "reference", PRIOR_GRAY_DARK.lower(): "prior"}
    for lab, c in colors.items():
        if not re.fullmatch(r"#[0-9a-fA-F]{6}", c):
            raise ValueError(f"color of {lab!r} must look like #rrggbb, got {c!r}")
        if c.lower() in seen:
            raise ValueError(f"{lab!r} and {seen[c.lower()]!r} have the same color {c}")
        seen[c.lower()] = lab
    return colors


def checkpoint_colors(labels, main_index=None):
    """Blue steps for VLM checkpoints in training order: the main one (default: last) is the VLM
    blue, each earlier checkpoint one step lighter, each later one one step darker."""
    k = len(labels)
    mi = k - 1 if main_index is None else main_index
    return {lab: BLUE_RAMP[min(650, max(250, 450 + 100 * (i - mi)))]
            for i, lab in enumerate(labels)}


def lighten(hex_color, f):
    """Blend a color with white by fraction f (0 = unchanged, 1 = white)."""
    h = hex_color.lstrip("#")
    rgb = [int(h[i:i + 2], 16) for i in (0, 2, 4)]
    return "#" + "".join(f"{int(round(c + (255 - c) * f)):02x}" for c in rgb)


# ------------------------------------------------------------------ metrics access
def est_ci(node):
    """(est, lo, hi) from a bootstrap result node, or None if absent or non-finite."""
    if not isinstance(node, dict) or "est" not in node:
        return None
    e = node.get("est")
    lo, hi = (node.get("ci") or [None, None])[:2]
    if e is None or not math.isfinite(e):
        return None
    lo = e if lo is None or not math.isfinite(lo) else lo
    hi = e if hi is None or not math.isfinite(hi) else hi
    return float(e), float(lo), float(hi)


def interpretable(metrics, key, struct="lv"):
    return bool(metrics.get("interpretable", {}).get(key, {}).get(struct, False))


def mean_iou(metrics, key, struct):
    return est_ci(metrics.get("localization", {}).get(key, {}).get(struct, {}).get("mean_iou"))


def r_sys(metrics, key, struct="lv", centered=True):
    """Gated R_sys; None if absent or the cell is 'not interpretable'."""
    g = metrics.get("responsiveness", {}).get(key, {}).get(struct)
    if not g or not g.get("interpretable", False):
        return None
    return est_ci(g.get("centered" if centered else "uncentered"))


def r_warp(metrics, key, struct="lv", scale_key="110"):
    g = metrics.get("warp", {}).get(key, {}).get(struct, {}).get(scale_key)
    if not g or not g.get("interpretable", False):
        return None
    return est_ci(g.get("ratio_uncentered"))


SPLIT_NAMES = {"val": "validation", "test": "test", "train": "training"}


def default_footer(metrics):
    m = metrics.get("meta", {})
    split = SPLIT_NAMES.get(m.get("split"), m.get("split", "?"))
    return (f"CAMUS {split} split: {m.get('n_patients', '?')} patients, "
            f"{m.get('n_frames', '?')} frames. Bars: 95% patient-level bootstrap intervals "
            f"({m.get('n_resamples', '?')} resamples).")


def _watermark(fig, text, fontsize=24):
    if text:
        fig.text(0.5, 0.5, text, rotation=15, ha="center", va="center", fontsize=fontsize,
                 color="#9a9890", alpha=0.2, fontweight="bold", zorder=100)


def _style_axis(ax, grid_axis="x"):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, lw=0.7, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=3, labelsize=10)


def _save(fig, out_base, formats):
    files = []
    for ext in formats:
        p = f"{out_base}.{ext}"
        kw = {"metadata": {"Date": None}} if ext == "svg" else {}
        if ext == "png":
            kw = {"pil_kwargs": {"optimize": True}}
        fig.savefig(p, dpi=200, facecolor=SURFACE, **kw)
        files.append(p)
    return files


# ------------------------------------------------------------------ 1. main figure
def main_figure(metrics, arms, out_base, resp_arms=None, watermark=None, footer=None,
                structs=(("lv", "LV cavity"), ("la", "Left atrium")), resp_struct="lv",
                warp_key="110", formats=("png", "svg", "pdf"), colors=None):
    """Two-panel main figure.

    arms: [(label, metrics_key), ...] in display order (top to bottom); arms whose key is not in
      the metrics are skipped. resp_arms: labels drawn in the responsiveness panel (default: all
      arms that are not zero-shot). Arms whose responsiveness is 'not interpretable' are never
      drawn there; their row carries a short note instead.
    Returns {"iou": {label: {struct: (est, lo, hi)}}, "prior": {struct: (est, lo, hi)},
             "resp": {label: {"centered", "uncentered", "warp": (est, lo, hi) | None}},
             "not_interpretable": [labels], "rows": [labels], "files": [paths]}.
    """
    plt = setup()
    from matplotlib.lines import Line2D
    arms = [(lab, key) for lab, key in arms if key in metrics.get("localization", {})]
    if not arms:
        raise ValueError("none of the arms is in the metrics")
    colors = colors or assign_colors(arms)
    if resp_arms is None:
        resp_arms = [lab for lab, key in arms if infer_role(lab, key) != "zeroshot"]
    rows = [lab for lab, _ in arms]
    keys = dict(arms)
    y = {lab: i for i, lab in enumerate(rows)}
    n = len(rows)

    fig = plt.figure(figsize=(8.0, 3.5), dpi=200)
    XR = 0.505
    y0, h = 0.215, 0.5
    ax_iou = [fig.add_axes([0.168, y0, 0.125, h]), fig.add_axes([0.338, y0, 0.125, h])]
    ax_r = fig.add_axes([XR, y0, 0.985 - XR, h])
    out = {"iou": {}, "prior": {}, "resp": {}, "not_interpretable": [], "rows": rows,
           "resp_drawn": []}
    ybot, ytop = n - 0.5 + 0.55, -0.55        # bottom band holds the reference-line labels
    yband = n - 0.5 + 0.47

    # left: mean IoU, one sub-axis per structure, prior as a reference line
    for ax, (s, sname) in zip(ax_iou, structs):
        _style_axis(ax)
        pr = mean_iou(metrics, "prior", s)
        out["prior"][s] = pr
        if pr:
            ax.axvspan(pr[1], pr[2], color="#ecebe6", lw=0, zorder=0.5)
            ax.axvline(pr[0], color=PRIOR_GRAY, lw=1.2, ls=(0, (4, 2)), zorder=1)
            ax.text(pr[0] - 0.03, yband, f"prior\n{pr[0]:.2f}", ha="right", va="bottom",
                    fontsize=9, color=INK2, linespacing=0.95)
        for lab in rows:
            v = mean_iou(metrics, keys[lab], s)
            out["iou"].setdefault(lab, {})[s] = v
            if v is None:
                continue
            ax.plot([v[1], v[2]], [y[lab]] * 2, color=colors[lab], lw=2.2,
                    solid_capstyle="round", zorder=3)
            ax.plot(v[0], y[lab], "o", ms=7.5, color=colors[lab], mec="white", mew=1.2,
                    zorder=4)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1])
        ax.set_xticklabels(["0", "0.5", "1"])
        ax.set_ylim(ybot, ytop)
        ax.set_title(sname, fontsize=10.5, color=INK, pad=4)
        ax.set_xlabel("mean IoU", fontsize=10, labelpad=1)
        ax.set_yticks(range(n))
        ax.tick_params(axis="y", length=0)
    ax_iou[0].set_yticklabels(rows, fontsize=11, color=INK)
    ax_iou[1].set_yticklabels([])

    # right: responsiveness for the LV
    _style_axis(ax_r)
    offs = {"centered": -0.22, "uncentered": 0.0, "warp": 0.22}
    vals = []
    for lab in rows:
        key = keys[lab]
        ok = interpretable(metrics, key, resp_struct)
        if not ok:
            out["not_interpretable"].append(lab)
            ax_r.text(0.03, y[lab], "not interpretable: mean IoU not above the prior",
                      transform=ax_r.get_yaxis_transform(), ha="left", va="center",
                      fontsize=9, color=MUTED, style="italic", zorder=5,
                      bbox=dict(facecolor=SURFACE, lw=0, pad=1))
            continue
        if lab not in resp_arms:
            continue
        r = {"centered": r_sys(metrics, key, resp_struct, True),
             "uncentered": r_sys(metrics, key, resp_struct, False),
             "warp": r_warp(metrics, key, resp_struct, warp_key)}
        out["resp"][lab] = r
        out["resp_drawn"].append(lab)
        c = colors[lab]
        for kind, v in r.items():
            if v is None:
                continue
            vals += [v[1], v[2]]
            yy = y[lab] + offs[kind]
            lc = lighten(c, 0.5) if kind == "uncentered" else c
            ax_r.plot([v[1], v[2]], [yy] * 2, color=lc, lw=1.8, solid_capstyle="round",
                      zorder=3)
            if kind == "centered":
                ax_r.plot(v[0], yy, "o", ms=7.5, color=c, mec="white", mew=1.2, zorder=4)
            elif kind == "uncentered":
                ax_r.plot(v[0], yy, "o", ms=6, color=lc, mec="white", mew=1.0, zorder=4)
            else:
                ax_r.plot(v[0], yy, "o", ms=6.5, mfc="white", mec=c, mew=1.6, zorder=4)
    lo = min([-0.2] + vals) - 0.05
    hi = max([1.2] + vals) + 0.05
    ax_r.set_xlim(lo, hi)
    ax_r.set_xticks([t for t in np.arange(-1.0, 3.01, 0.5) if lo <= t <= hi])
    ax_r.xaxis.set_major_formatter(
        __import__("matplotlib").ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax_r.axvline(0, color=PRIOR_GRAY, lw=1.2, ls=(0, (4, 2)), zorder=1)
    ax_r.axvline(1, color=INK2, lw=1.2, zorder=1)
    ax_r.text(0.025, yband, "prior", ha="left", va="bottom", fontsize=9, color=INK2)
    ax_r.text(0.975, yband, "full change", ha="right", va="bottom", fontsize=9, color=INK2)
    ax_r.set_ylim(ybot, ytop)
    ax_r.set_yticks(range(n))
    ax_r.set_yticklabels([])
    ax_r.tick_params(axis="y", length=0)
    ax_r.set_xlabel("responsiveness R (LV)", fontsize=10, labelpad=1)

    # titles, subtitles and the marker key
    fig.text(0.012, 0.975, "Where is the box?", fontsize=12.5, fontweight="bold", color=INK,
             ha="left", va="top")
    fig.text(0.012, 0.89, "mean IoU with the reference box", fontsize=10,
             color=INK2, ha="left", va="top")
    xr = XR
    fig.text(xr - 0.012, 0.975, "How much of the change does it follow?", fontsize=12.5,
             fontweight="bold", color=INK, ha="left", va="top")
    fig.text(xr - 0.012, 0.89, "slope R: 1 = follows the full change, 0 = none", fontsize=10,
             color=INK2, ha="left", va="top")
    kc = INK2
    handles = [
        Line2D([], [], ls="none", marker="o", ms=7, color=kc, mec="white",
               label="ED→ES centered"),
        Line2D([], [], ls="none", marker="o", ms=6, color=lighten(kc, 0.5), mec="white",
               label="uncentered"),
        Line2D([], [], ls="none", marker="o", ms=6.5, mfc="white", mec=kc, mew=1.5,
               label="×1.10 warp")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(xr - 0.016, 0.82),
               ncol=3, frameon=False, fontsize=10, handletextpad=0.1, columnspacing=1.0,
               borderaxespad=0, borderpad=0)
    fig.text(0.012, 0.02, footer if footer is not None else default_footer(metrics),
             fontsize=8.5, color=MUTED, ha="left", va="bottom")
    _watermark(fig, watermark)
    out["files"] = _save(fig, out_base, formats)
    plt.close(fig)
    return out


# ------------------------------------------------------------------ 2. scatter (contraction)
def area_change(b_ed, b_es):
    a0 = (b_ed[2] - b_ed[0]) * (b_ed[3] - b_ed[1])
    a1 = (b_es[2] - b_es[0]) * (b_es[3] - b_es[1])
    return 1.0 - a1 / a0


def contraction_points(index_records, preds, split, patients, struct="lv"):
    """Per patient-view (true, predicted) box-area change ED->ES.

    index_records: build_index rows; preds: {(frame_key, struct, cond): {"box": ...}} as
    returned by predio.read_predictions. Pairs with a missing predicted box are excluded and
    counted. Returns (true array, pred array, n_excluded_missing_box, n_ref_missing).
    """
    rmap = {(r["pid"], r["view"], r["phase"]): r for r in index_records if r["split"] == split}
    t, p = [], []
    n_excl = n_ref = 0
    for pid in patients:
        for v in ("2CH", "4CH"):
            re_, rs_ = rmap.get((pid, v, "ED")), rmap.get((pid, v, "ES"))
            if re_ is None or rs_ is None:
                raise ValueError(f"index lacks {pid} {v}")
            t0, t1 = re_["box_px"].get(struct), rs_["box_px"].get(struct)
            if t0 is None or t1 is None:
                n_ref += 1
                continue
            b0 = preds.get((f"{pid}_{v}_ED", struct, "clean"), {}).get("box")
            b1 = preds.get((f"{pid}_{v}_ES", struct, "clean"), {}).get("box")
            if b0 is None or b1 is None:
                n_excl += 1
                continue
            t.append(area_change(t0, t1))
            p.append(area_change(b0, b1))
    return np.array(t, float), np.array(p, float), n_excl, n_ref


def scatter_figure(points, metrics, arms, out_path, watermark=None, footer=None, colors=None,
                   lims=(-0.2, 0.8)):
    """One small panel per arm: true vs predicted LV box-area change (1 - area ES / area ED).

    points: {label: (true, pred, n_excluded, n_ref_missing)}; arms: [(label, key)] in order.
    Axes are fixed to `lims` (widened if the true values need it); predicted values outside are
    drawn as triangles on the edge and counted in the panel. The least-squares line uses all
    points. Arms whose contraction cell is 'not interpretable' get an empty panel with a note.
    Returns {"panels": {label: {"n", "n_outside", "ratio", "spearman", "slope", "drawn"}},
             "files": [...]}.
    """
    plt = setup()
    arms = [(lab, key) for lab, key in arms if lab in points]
    colors = colors or assign_colors(arms)
    k = len(arms)
    fig, axs = plt.subplots(1, k, figsize=(2.6 * k + 0.45, 3.35), dpi=200, squeeze=False)
    axs = axs[0]
    allt = np.concatenate([points[lab][0] for lab, _ in arms] + [np.array(lims)])
    lo = min(lims[0], math.floor(allt.min() * 10) / 10)
    hi = max(lims[1], math.ceil(allt.max() * 10) / 10)
    out = {"panels": {}}
    for ax, (lab, key) in zip(axs, arms):
        tr, pr, n_excl, _ = points[lab]
        _style_axis(ax, grid_axis="both")
        ax.tick_params(labelsize=9)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.plot([lo, hi], [lo, hi], color=PRIOR_GRAY, lw=1, ls=(0, (4, 2)), zorder=1)
        ax.set_title(lab, fontsize=10.5, color=INK, pad=4)
        ax.set_xlabel("true", fontsize=9.5, labelpad=1)
        c = metrics.get("contraction", {}).get(key, {})
        info = {"n": int(len(tr)), "n_excluded": int(n_excl), "drawn": False, "n_outside": 0}
        if not c.get("interpretable", False):
            ax.text(0.5, 0.5, "not interpretable", transform=ax.transAxes, ha="center",
                    va="center", fontsize=9, color=MUTED, style="italic")
            out["panels"][lab] = info
            continue
        col = colors[lab]
        inside = (pr >= lo) & (pr <= hi)
        ax.scatter(tr[inside], pr[inside], s=14, color=col, alpha=0.75, lw=0.4,
                   edgecolors="white", zorder=3)
        if (~inside).any():
            pe = np.clip(pr[~inside], lo, hi)
            mk = np.where(pr[~inside] < lo, "v", "^")
            for m_ in ("v", "^"):
                sel = mk == m_
                if sel.any():
                    ax.scatter(tr[~inside][sel], pe[sel], s=22, marker=m_, color=col,
                               lw=0, zorder=3, clip_on=False)
        info["n_outside"] = int((~inside).sum())
        if len(tr) >= 2 and np.ptp(tr) > 0:
            b1, b0 = np.polyfit(tr, pr, 1)
            xs = np.array([tr.min(), tr.max()])
            ax.plot(xs, b0 + b1 * xs, color=col, lw=2, zorder=4, solid_capstyle="round")
            info["slope"] = float(b1)
        ratio = est_ci(c.get("area_change_ratio_of_means"))
        rho = est_ci(c.get("area_change_spearman_with_truth"))
        info.update(ratio=ratio, spearman=rho, drawn=True)
        import matplotlib.patheffects as pe_
        halo = [pe_.withStroke(linewidth=2.5, foreground="white")]
        lines = []
        if ratio:
            lines.append(f"ratio of means {ratio[0]:.2f} ({ratio[1]:.2f}–{ratio[2]:.2f})")
        if rho:
            lines.append(f"Spearman {rho[0]:.2f}")
        ax.text(0.03, 0.975, "\n".join(lines), transform=ax.transAxes, ha="left", va="top",
                fontsize=8, color=INK2, linespacing=1.25, zorder=6, path_effects=halo)
        note = f"n = {len(tr)}" + (f", {n_excl} missing" if n_excl else "")
        if info["n_outside"]:
            sym = ("▼" if (pr < lo).any() else "") + ("▲" if (pr > hi).any() else "")
            note += f"; {info['n_outside']} off scale ({sym}, at the edge)"
        ax.text(0.97, 0.03, note, transform=ax.transAxes, ha="right", va="bottom",
                fontsize=7.5, color=INK2, zorder=6, path_effects=halo)
        out["panels"][lab] = info
    axs[0].set_ylabel("predicted", fontsize=9.5, labelpad=1)
    for ax in axs[1:]:
        ax.set_yticklabels([])
    fig.suptitle("LV box-area change from ED to ES, per patient-view", fontsize=10.5,
                 color=INK, x=0.02, ha="left", y=0.975)
    fig.subplots_adjust(left=0.1 if k > 1 else 0.19, right=0.98, top=0.82, bottom=0.2,
                        wspace=0.08)
    fig.text(0.015, 0.02, footer or "1 − box area(ES) / box area(ED); box-derived, not EF or "
             "FAC.\nColored line: least squares. Dashed: identity.", fontsize=7.5,
             color=MUTED, ha="left", va="bottom", linespacing=1.2)
    _watermark(fig, watermark, fontsize=20)
    fig.savefig(out_path, dpi=200, facecolor=SURFACE, pil_kwargs={"optimize": True})
    plt.close(fig)
    out["files"] = [out_path]
    return out


def _place_labels(ax, items, obstacles_px, offsets=((8, 5), (-8, 5), (8, -5), (-8, -5),
                                                     (0, 12), (0, -12))):
    """Place text labels near points without overlapping each other or the obstacles.

    items: [(text, (x, y) data, kwargs)]. obstacles_px: list of matplotlib Bbox in display
    pixels. Tries each offset (points) in order and keeps the first free one.
    """
    fig = ax.figure
    r = fig.canvas.get_renderer()
    placed = list(obstacles_px)
    ax_bb = ax.get_window_extent(r)
    for text, xy, kw in items:
        best = None
        for dx, dy in offsets:
            ha = "left" if dx > 0 else "right" if dx < 0 else "center"
            va = "bottom" if dy > 0 else "top"
            t = ax.annotate(text, xy, xytext=(dx, dy), textcoords="offset points", ha=ha,
                            va=va, **kw)
            bb = t.get_window_extent(r).expanded(1.04, 1.1)
            ok = (bb.x0 >= ax_bb.x0 and bb.x1 <= ax_bb.x1 and bb.y0 >= ax_bb.y0
                  and bb.y1 <= ax_bb.y1 and not any(bb.overlaps(o) for o in placed))
            if ok:
                best = t
                placed.append(bb)
                break
            t.remove()
        if best is None:  # fall back to the first offset
            dx, dy = offsets[0]
            t = ax.annotate(text, xy, xytext=(dx, dy), textcoords="offset points", ha="left",
                            va="bottom", **kw)
            placed.append(t.get_window_extent(r))


def dose_figure(metrics, arms, out_path, path_labels=(), watermark=None, footer=None,
                colors=None, struct="lv"):
    """R_sys (centered) against mean IoU for the given arms; VLM checkpoints connected in order.

    arms: [(label, key)]; path_labels: labels connected by arrows, in training order (the last
    one takes the fine-tuned VLM blue, earlier ones lighter steps). Arms that are not
    interpretable for `struct` are not drawn (returned in 'skipped').
    """
    plt = setup()
    arms = [(lab, key) for lab, key in arms if key in metrics.get("localization", {})]
    path_labels = [p for p in path_labels if p in dict(arms)]
    base = assign_colors([(lab, key) for lab, key in arms if lab not in path_labels])
    base.update(checkpoint_colors(path_labels))
    if colors:
        base.update(colors)
    colors = base
    fig, ax = plt.subplots(figsize=(4.6, 3.6), dpi=200)
    _style_axis(ax, grid_axis="both")
    ax.tick_params(labelsize=9)
    pts, skipped = {}, []
    for lab, key in arms:
        x = mean_iou(metrics, key, struct)
        yv = r_sys(metrics, key, struct, True)
        if x is None or yv is None:
            skipped.append(lab)
            continue
        pts[lab] = (x, yv)
    pr = mean_iou(metrics, "prior", struct)
    xs_all = [v for x, _ in pts.values() for v in x[1:]] + ([pr[0]] if pr else [])
    ys_all = [v for _, yv in pts.values() for v in yv[1:]] + [0.0]
    xlo = max(0.0, min(xs_all) - 0.05) if xs_all else 0
    xhi = min(1.0, max(xs_all) + 0.05) if xs_all else 1
    ylo = min(-0.1, min(ys_all) - 0.05)
    yhi = max(1.1, max(ys_all) + 0.08)
    ax.set_xlim(xlo, xhi)
    ax.set_ylim(ylo, yhi)
    ax.axhline(1, color=INK2, lw=1, zorder=1)
    ax.axhline(0, color=PRIOR_GRAY, lw=1, ls=(0, (4, 2)), zorder=1)
    ax.text(xlo + 0.01 * (xhi - xlo), 1.0, "follows the full change", ha="left", va="bottom",
            fontsize=8, color=INK2)
    path_pts = [p for p in path_labels if p in pts]
    for a_, b_ in zip(path_pts[:-1], path_pts[1:]):
        ax.annotate("", xy=(pts[b_][0][0], pts[b_][1][0]), xytext=(pts[a_][0][0], pts[a_][1][0]),
                    arrowprops=dict(arrowstyle="-|>", color=BLUE_RAMP[350], lw=1.2,
                                    shrinkA=6, shrinkB=6, mutation_scale=10), zorder=2)
    artists = []
    for lab, (x, yv) in pts.items():
        c = colors[lab]
        artists += ax.plot([x[1], x[2]], [yv[0]] * 2, color=c, lw=1.6, zorder=3,
                           solid_capstyle="round")
        artists += ax.plot([x[0]] * 2, [yv[1], yv[2]], color=c, lw=1.6, zorder=3,
                           solid_capstyle="round")
        artists += ax.plot(x[0], yv[0], "o", ms=7.5, color=c, mec="white", mew=1.2, zorder=4)
    if pr:
        artists += ax.plot(pr[0], 0, "s", ms=6.5, color=PRIOR_GRAY, mec="white", mew=1,
                           zorder=4)
    ax.set_xlabel("mean IoU (LV)", fontsize=9.5)
    ax.set_ylabel("R, ED→ES centered (LV)", fontsize=9.5)
    fig.suptitle("Localization and responsiveness, by model and checkpoint", fontsize=10,
                 color=INK, x=0.02, ha="left", y=0.975)
    fig.subplots_adjust(left=0.15, right=0.97, top=0.88, bottom=0.21)
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    obstacles = [a.get_window_extent(r) for a in artists] + [ax.texts[0].get_window_extent(r)]
    items = [(lab, (x[0], yv[0]), dict(fontsize=9, color=INK, zorder=5))
             for lab, (x, yv) in pts.items()]
    if pr:
        items.append(("image-blind prior", (pr[0], 0.0), dict(fontsize=8.5, color=INK2)))
    _place_labels(ax, items, obstacles)
    m = metrics.get("meta", {})
    fig.text(0.015, 0.02, footer or (
        f"CAMUS {SPLIT_NAMES.get(m.get('split'), m.get('split', '?'))} split, "
        f"{m.get('n_patients', '?')} patients. Lines: 95% bootstrap intervals.\n"
        "Descriptive only; arrows join checkpoints of one training run."),
        fontsize=7, color=MUTED, ha="left", va="bottom", linespacing=1.2)
    _watermark(fig, watermark, fontsize=18)
    fig.savefig(out_path, dpi=200, facecolor=SURFACE, pil_kwargs={"optimize": True})
    plt.close(fig)
    return {"points": pts, "skipped": skipped, "path": path_labels, "colors": colors,
            "files": [out_path]}


# ------------------------------------------------------------------ 4. GIF
CLIP_COND = "clip"
_CLIP_PHASE = re.compile(r"^f(\d+)$")


def clip_phase(idx):
    return f"f{int(idx):02d}"


def clip_qid(pid, view, idx, struct="lv"):
    return f"{pid}_{view}_{clip_phase(idx)}|{struct}|{CLIP_COND}"


def clip_row(pid, view, idx, box_norm, struct="lv"):
    return {"qid": clip_qid(pid, view, idx, struct), "pid": pid, "view": view,
            "phase": clip_phase(idx), "struct": struct, "cond": CLIP_COND,
            "status": "box" if box_norm is not None else "none",
            "box_norm": None if box_norm is None else [float(v) for v in box_norm]}


def read_clip_predictions(path, pid, view, n_frames, struct="lv"):
    """{frame index: normalized box | None} for one clip from a contract JSONL.

    Rows of other clips or structures are ignored. A row must have qid consistent with its
    fields, cond 'clip', phase f<NN>; boxes are clipped to [0, 1] and a box without area after
    clipping counts as missing. Frames without a row are missing.
    """
    out = {}
    with open(path) as f:
        for ln_no, ln in enumerate(f, 1):
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("pid") != pid or r.get("view") != view or r.get("struct") != struct:
                continue
            m = _CLIP_PHASE.match(str(r.get("phase", "")))
            if r.get("cond") != CLIP_COND or not m:
                raise ValueError(f"{path}:{ln_no}: not a clip row")
            idx = int(m.group(1))
            if r.get("qid") != clip_qid(pid, view, idx, struct):
                raise ValueError(f"{path}:{ln_no}: qid does not match its fields")
            if not 0 <= idx < n_frames:
                raise ValueError(f"{path}:{ln_no}: frame {idx} outside 0..{n_frames - 1}")
            if idx in out:
                raise ValueError(f"{path}:{ln_no}: duplicate frame {idx}")
            b = r.get("box_norm") if r.get("status") == "box" else None
            if b is not None:
                b = [min(1.0, max(0.0, float(v))) for v in b]
                if b[2] - b[0] <= 0 or b[3] - b[1] <= 0:
                    b = None
            out[idx] = b
    return out


def clip_order(ed_idx, es_idx):
    """Stored frame indices from ED to ES (inclusive), whatever the storage direction."""
    step = 1 if es_idx >= ed_idx else -1
    return list(range(ed_idx, es_idx + step, step))


def loop_order(ed_idx, es_idx):
    """ED -> ES -> back to just after ED (the GIF loops back to ED)."""
    fwd = clip_order(ed_idx, es_idx)
    return fwd + fwd[-2:0:-1]


def check_clip(seq):
    """Refuse a clip whose direction cannot be trusted or whose display is not apex-up."""
    if not seq.get("lv_area_consistent", False):
        raise ValueError("clip not eligible: LV area at the cfg ED index is not larger than at "
                         "the ES index (ED/ES indices disagree with the frames)")
    m = seq["masks"][seq["ed_idx"]]
    ly, ay = np.nonzero(m == 1)[0], np.nonzero(m == 3)[0]
    if len(ly) and len(ay) and ly.mean() >= ay.mean():
        raise ValueError("clip not in apex-up display orientation (LV not above LA)")


def _box_area(b):
    return float("nan") if b is None else max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def clip_traces(seq, models, struct_label=1):
    """Area traces over the ED->ES order, relative to the reference box area at ED.

    models: [(label, {idx: box_norm | None})]. Returns (order, {"reference": array,
    label: array (NaN where the box is missing)}, ref_boxes_norm {idx: box}).
    """
    masks = seq["masks"]
    T, H, W = masks.shape
    order = clip_order(seq["ed_idx"], seq["es_idx"])
    ref = {}
    for i in order:
        b = tight_box(masks[i] == struct_label)
        ref[i] = None if b is None else [b[0] / W, b[1] / H, b[2] / W, b[3] / H]
    a0 = _box_area(ref[order[0]])
    tr = {"reference": np.array([_box_area(ref[i]) / a0 for i in order])}
    for lab, boxes in models:
        tr[lab] = np.array([_box_area(boxes.get(i)) / a0 for i in order])
    return order, tr, ref


def _repel(ys, min_gap):
    """Spread label y positions (data units, any order) so neighbors are >= min_gap apart."""
    idx = np.argsort(ys)
    pos = np.array(ys, float)[idx]
    for _ in range(50):
        moved = False
        for j in range(1, len(pos)):
            if pos[j] - pos[j - 1] < min_gap:
                mid = (pos[j] + pos[j - 1]) / 2
                pos[j - 1], pos[j] = mid - min_gap / 2, mid + min_gap / 2
                moved = True
        if not moved:
            break
    out = np.empty_like(pos)
    out[idx] = pos
    return out


_TAG_CORNERS = (("tl", "above"), ("br", "below"), ("tr", "above"), ("bl", "below"))


def _draw_tag(ax, box_px, text, color, corner, W, H, fontsize):
    x = box_px[0] if corner[0][1] == "l" else box_px[2]
    yb = box_px[1] if corner[0][0] == "t" else box_px[3]
    ha = "left" if corner[0][1] == "l" else "right"
    va = "bottom" if corner[1] == "above" else "top"
    yb = min(max(yb, 14), H - 14)
    ax.text(x, yb + (-2 if va == "bottom" else 2), text, color=color, fontsize=fontsize,
            ha=ha, va=va, fontweight="bold",
            bbox=dict(facecolor="black", alpha=0.6, pad=1.2, lw=0), zorder=6, clip_on=True)


def _draw_frame_image(ax, img, mask, models_boxes, prior_px, colors, W, H, tag_size=7.5,
                      show_tags=True):
    import matplotlib.patches as mp
    ax.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="antialiased",
              extent=(0, W, H, 0))
    if mask is not None and (mask == 1).any():
        # pixel (r, c) covers [c, c+1) x [r, r+1): sample at pixel centers, no flip
        ax.contour(np.arange(W) + 0.5, np.arange(H) + 0.5, (mask == 1).astype(float),
                   levels=[0.5], colors="white", linewidths=0.7, alpha=0.85)
    if prior_px is not None:
        ax.add_patch(mp.Rectangle((prior_px[0], prior_px[1]), prior_px[2] - prior_px[0],
                                  prior_px[3] - prior_px[1], fill=False, ec=PRIOR_GRAY_DARK,
                                  lw=1.1, ls=(0, (3, 2)), zorder=4))
        if show_tags:
            _draw_tag(ax, prior_px, "prior", PRIOR_GRAY_DARK, _TAG_CORNERS[3], W, H, tag_size)
    for j, (lab, b) in enumerate(models_boxes):
        if b is None:
            continue
        bp = [b[0] * W, b[1] * H, b[2] * W, b[3] * H]
        ax.add_patch(mp.Rectangle((bp[0], bp[1]), bp[2] - bp[0], bp[3] - bp[1], fill=False,
                                  ec=colors[lab], lw=1.6, zorder=5))
        if show_tags:
            _draw_tag(ax, bp, lab, colors[lab], _TAG_CORNERS[j % 3], W, H, tag_size)
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")


def subsample(order, step):
    """Every step-th index of an ED->ES order, always keeping ED and ES."""
    sub = list(order[::step])
    if sub[-1] != order[-1]:
        sub.append(order[-1])
    return sub


def _draw_legend_row(fig, y, entries, fontsize=7.5):
    """One row of colored legend entries [(text, color)] from the left at figure height y."""
    r = fig.canvas.get_renderer()
    x = 0.01
    for text, col in entries:
        t = fig.text(x, y, text, ha="left", va="center", fontsize=fontsize, color=col)
        x += t.get_window_extent(r).width / fig.bbox.width + 0.025


def render_clip(seq, models, prior_norm=None, banner=None, caption=None, width_px=480,
                colors=None, frame_ms=80, total_ms=6000, step=1, legend=False):
    """Render the ED->ES->ED loop of one clip.

    seq: dict like fth.io.load_half_sequence (frames, masks, ed_idx, es_idx,
      lv_area_consistent). models: [(label, {idx: box_norm | None})]. prior_norm: static box.
    step: show every step-th stored frame (ED and ES always shown; the trace keeps all frames).
    ED and ES are held so that one loop lasts about total_ms (holds 0.5 to 2 s).
    legend: a row under the caption names each arm in its color (and the prior), and the boxes
    carry no tags (used with four model series, where tags would collide); off: as before.
    Returns (frames: list of HxWx3 uint8, durations_ms: list, info dict with 'order' (all
    stored indices ED->ES), 'shown' (the subsample), 'loop', 'traces', 'colors').
    """
    plt = setup()
    check_clip(seq)
    imgs, masks = seq["frames"], seq["masks"]
    T, H, W = masks.shape
    order, traces, ref_boxes = clip_traces(seq, models)
    shown = subsample(order, step)
    loop = shown + shown[-2:0:-1]
    hold_ms = int(min(2000, max(500, (total_ms - frame_ms * (len(loop) - 2)) / 2)))
    labels = [lab for lab, _ in models]
    colors = colors or assign_colors([(lab, lab) for lab in labels], dark=True)
    prior_px = None if prior_norm is None else [prior_norm[0] * W, prior_norm[1] * H,
                                                prior_norm[2] * W, prior_norm[3] * H]
    dpi = 100
    wi = width_px / dpi
    img_h = wi * H / W
    ban_h = 0.24 if banner else 0.0
    trace_h, foot_h, top_h = 1.45, 0.62, 0.22
    leg_h = 0.2 if legend else 0.0
    fig_h = ban_h + top_h + img_h + trace_h + foot_h + leg_h
    fig = plt.figure(figsize=(wi, fig_h), dpi=dpi, facecolor="black")
    ax_img = fig.add_axes([0, (foot_h + trace_h) / fig_h, 1, img_h / fig_h])
    ax_tr = fig.add_axes([0.11, (foot_h + 0.3) / fig_h, 0.66, (trace_h - 0.42) / fig_h])
    ax_pg = fig.add_axes([0.62, (foot_h + trace_h + img_h + leg_h + 0.03) / fig_h, 0.34,
                          (top_h - 0.06) / fig_h])
    xpos = np.arange(len(order))
    prior_rel = None if prior_norm is None else \
        _box_area(prior_norm) / _box_area(ref_boxes[order[0]])
    pos_of = {idx: k for k, idx in enumerate(order)}
    boxes_of = dict(models)
    frames, durs = [], []
    for idx in loop:
        ax_img.clear()
        ax_tr.clear()
        ax_pg.clear()
        _draw_frame_image(ax_img, imgs[idx], masks[idx],
                          [(lab, boxes_of[lab].get(idx)) for lab in labels], prior_px,
                          colors, W, H, show_tags=not legend)
        # progress marker ED ... ES
        k = pos_of[idx]
        frac = k / max(1, len(order) - 1)
        ax_pg.set_xlim(-0.32, 1.32)
        ax_pg.set_ylim(-1, 1)
        ax_pg.axis("off")
        ax_pg.plot([0, 1], [0, 0], color="#6f6e69", lw=2, solid_capstyle="round")
        ax_pg.plot([0, frac], [0, 0], color="white", lw=2, solid_capstyle="round")
        ax_pg.plot(frac, 0, "o", ms=6, color="white")
        ax_pg.text(-0.06, 0, "ED", ha="right", va="center", color="white", fontsize=8.5,
                   fontweight="bold" if k == 0 else "normal")
        ax_pg.text(1.06, 0, "ES", ha="left", va="center", color="white", fontsize=8.5,
                   fontweight="bold" if k == len(order) - 1 else "normal")
        # trace
        ax_tr.set_facecolor("black")
        for sp in ("top", "right"):
            ax_tr.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax_tr.spines[sp].set_color("#6f6e69")
        ax_tr.tick_params(colors="#c3c2b7", labelsize=7.5, length=2)
        ax_tr.grid(axis="y", color="#2c2c2a", lw=0.6)
        ax_tr.set_axisbelow(True)
        ends = []                                  # (label, x, y, color) of each curve end
        last = len(order) - 1
        if prior_rel is not None:
            ax_tr.plot(xpos, np.full(len(xpos), prior_rel), color=PRIOR_GRAY_DARK, lw=1.1,
                       ls=(0, (3, 2)))
            ends.append(("prior", last, prior_rel, PRIOR_GRAY_DARK))
        for lab in labels:
            ax_tr.plot(xpos, traces[lab], color=colors[lab], lw=2.2, zorder=3)
            fin = np.nonzero(np.isfinite(traces[lab]))[0]
            if len(fin):
                ends.append((lab, fin[-1], traces[lab][fin[-1]], colors[lab]))
        # the reference goes on top, thinner, so a model that matches it stays visible
        ax_tr.plot(xpos, traces["reference"], color="white", lw=1.1, zorder=4)
        ends.append(("reference", last, traces["reference"][-1], "white"))
        ax_tr.axvline(k, color="#c3c2b7", lw=0.9)
        allv = np.concatenate([traces[t][np.isfinite(traces[t])] for t in traces] +
                              ([np.array([prior_rel])] if prior_rel is not None else []))
        ylo, yhi = math.floor(allv.min() * 10 - 0.5) / 10, math.ceil(allv.max() * 10 + 0.5) / 10
        ax_tr.set_ylim(ylo, yhi)
        ax_tr.set_xlim(-0.3, len(order) - 0.7)
        ax_tr.set_xticks([0, len(order) - 1])
        ax_tr.set_xticklabels(["ED", "ES"])
        ax_tr.set_ylabel("LV box area\n(÷ reference at ED)", color="#c3c2b7", fontsize=7.5,
                         labelpad=2)
        ly = _repel([e[2] for e in ends], (yhi - ylo) * 0.13)
        for (lab, xe, yv, col), yl in zip(ends, ly):
            ax_tr.annotate(lab, (xe, yv), xytext=(len(order) - 0.2, yl),
                           textcoords="data", ha="left", va="center", fontsize=7.5,
                           color=col, annotation_clip=False,
                           arrowprops=dict(arrowstyle="-", color=col, lw=0.5, alpha=0.6,
                                           shrinkA=0, shrinkB=1))
        # banner, caption and credit
        for t in list(fig.texts):
            t.remove()
        if banner:
            fig.text(0.5, 1 - (ban_h / 2) / fig_h, banner, ha="center", va="center",
                     fontsize=9, color="black", fontweight="bold",
                     bbox=dict(facecolor="#fab219", lw=0, pad=2.5))
        fig.text(0.01, 1 - (ban_h + top_h / 2) / fig_h, caption or "", ha="left",
                 va="center", fontsize=8, color="#c3c2b7")
        if legend:
            _draw_legend_row(fig, (foot_h + trace_h + img_h + leg_h / 2) / fig_h,
                             [(f"■ {lab}", colors[lab]) for lab in labels]
                             + ([("▭ prior (dashed)", PRIOR_GRAY_DARK)] if prior_px else []))
        fig.text(0.012, 0.25 / fig_h, CONTOUR_NOTE, ha="left", va="bottom", fontsize=7,
                 color="#c3c2b7", linespacing=1.15)
        fig.text(0.012, 0.06 / fig_h, CREDIT_FIG, ha="left", va="bottom", fontsize=7,
                 color="#c3c2b7")
        fig.canvas.draw()
        frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        durs.append(hold_ms if k in (0, len(order) - 1) else frame_ms)
    plt.close(fig)
    return frames, durs, {"order": order, "shown": shown, "loop": loop, "traces": traces,
                          "colors": colors, "hold_ms": hold_ms}


def gif_palette(fixed_hex, n_colors=32):
    """Palette image: the fixed colors (boxes, text, banner) plus evenly spaced grays."""
    from PIL import Image
    fixed = []
    for h in fixed_hex:
        h = h.lstrip("#")
        c = tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))
        if c not in fixed:
            fixed.append(c)
    n_gray = max(2, n_colors - len(fixed))
    grays = [(v, v, v) for v in np.linspace(0, 255, n_gray).round().astype(int)]
    cols = (fixed + [g for g in grays if g not in fixed])[:256]
    flat = [v for c in cols for v in c]
    flat += [0] * (768 - len(flat))
    pal = Image.new("P", (1, 1))
    pal.putpalette(flat)
    return pal


def save_gif(frames, durations, path, n_colors=32, fixed_colors=()):
    """Save RGB frames as a looping GIF with one shared palette (fixed colors + grays, no
    dithering, so box colors stay exact)."""
    from PIL import Image
    pal = gif_palette(list(fixed_colors), n_colors)
    q = [Image.fromarray(f).quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    q[0].save(path, save_all=True, append_images=q[1:], duration=list(durations), loop=0,
              optimize=False, disposal=1)
    return path


GIF_FIXED = ("#000000", "#ffffff", "#c3c2b7", "#6f6e69", "#2c2c2a", "#fab219",
             PRIOR_GRAY_DARK)


def render_stills(seq, models, prior_norm, out_path, colors=None, caption=None, banner=None):
    """3-panel PNG strip (ED / mid / ES) of one clip for a PDF. Returns {"picks", "files"}."""
    plt = setup()
    check_clip(seq)
    imgs, masks = seq["frames"], seq["masks"]
    T, H, W = masks.shape
    order = clip_order(seq["ed_idx"], seq["es_idx"])
    picks = [("ED", order[0]), ("mid", order[len(order) // 2]), ("ES", order[-1])]
    labels = [lab for lab, _ in models]
    colors = colors or assign_colors([(lab, lab) for lab in labels], dark=True)
    prior_px = None if prior_norm is None else [prior_norm[0] * W, prior_norm[1] * H,
                                                prior_norm[2] * W, prior_norm[3] * H]
    boxes_of = dict(models)
    panel_w = 2.4
    ban_h = 0.26 if banner else 0.0
    head_h, foot_h = 0.3, 0.5
    img_h = panel_w * H / W
    fig_h = ban_h + head_h + img_h + foot_h
    fig = plt.figure(figsize=(3 * panel_w, fig_h), dpi=200, facecolor="black")
    for j, (name, idx) in enumerate(picks):
        ax = fig.add_axes([j / 3 + 0.002, foot_h / fig_h, 1 / 3 - 0.004, img_h / fig_h])
        _draw_frame_image(ax, imgs[idx], masks[idx],
                          [(lab, boxes_of[lab].get(idx)) for lab in labels], prior_px,
                          colors, W, H, show_tags=False)
        ax.text(0.03, 0.97, f"{name} (frame {idx})", transform=ax.transAxes, ha="left",
                va="top", fontsize=8, color="white", fontweight="bold")
    if banner:
        fig.text(0.5, 1 - (ban_h / 2) / fig_h, banner, ha="center", va="center", fontsize=8,
                 color="black", fontweight="bold", bbox=dict(facecolor="#fab219", lw=0, pad=2))
    yk = 1 - (ban_h + head_h / 2) / fig_h
    r = fig.canvas.get_renderer()
    x = 0.01
    entries = ([(caption, "#c3c2b7")] if caption else []) + \
        [(f"■ {lab}", colors[lab]) for lab in labels] + \
        ([("▭ image-blind prior (dashed)", PRIOR_GRAY_DARK)] if prior_px else [])
    for text, col in entries:
        t = fig.text(x, yk, text, ha="left", va="center", fontsize=7.5, color=col)
        x += t.get_window_extent(r).width / fig.bbox.width + 0.025
    fig.text(0.01, 0.2 / fig_h, CONTOUR_NOTE.replace("\n", " "), ha="left", va="bottom",
             fontsize=6.5, color="#c3c2b7")
    fig.text(0.01, 0.04 / fig_h, CREDIT_FIG, ha="left", va="bottom", fontsize=6.5,
             color="#c3c2b7")
    fig.savefig(out_path, dpi=200, facecolor="black", pil_kwargs={"optimize": True})
    plt.close(fig)
    return {"picks": picks, "files": [out_path]}


# ------------------------------------------------------------------ 4. edge-change figure
EDGE_FIG_TEXT = {
    "x": "Actual change (% of image size)",
    "y": "Model's predicted change (% of image size)",
    "title": "How far each model's box follows the heart's own change",
    "dots": ("Each dot: how far one edge of the box around the left ventricle (the heart's main "
             "pumping chamber) moved in one patient's view between the relaxed (end-diastole) and "
             "the contracted (end-systole) frame,\nshown as that patient's own movement minus the "
             "average movement of that edge. Dashed line: the box follows the heart exactly "
             "(slope 1); solid line: fitted slope."),
}


def centered_edge_changes(index_records, preds, split, patients, struct="lv"):
    """Per patient-view-edge (true, predicted) ED->ES edge change, each centered by its own mean
    per view x edge (the centering of centered R_sys, SPEC 5.5); a missing predicted box counts as
    no change (dpred = 0). Returns (dt (n x 4), dp (n x 4), n_missing, n_ref_missing); the slope
    sum(dp dt) / sum(dt^2) equals the centered R_sys of the analysis (point estimate)."""
    from .boxes import norm_box
    rmap = {(r["pid"], r["view"], r["phase"]): r for r in index_records if r["split"] == split}
    dts, dps, views = [], [], []
    n_miss = n_ref = 0
    for pid in patients:
        for v in ("2CH", "4CH"):
            re_, rs_ = rmap[(pid, v, "ED")], rmap[(pid, v, "ES")]
            t0, t1 = re_["box_px"].get(struct), rs_["box_px"].get(struct)
            if t0 is None or t1 is None:
                n_ref += 1
                continue
            t0, t1 = norm_box(t0, re_["W"], re_["H"]), norm_box(t1, rs_["W"], rs_["H"])
            p0 = preds.get((f"{pid}_{v}_ED", struct, "clean"), {})
            p1 = preds.get((f"{pid}_{v}_ES", struct, "clean"), {})
            b0 = p0.get("box") if p0.get("status", "box") == "box" else None
            b1 = p1.get("box") if p1.get("status", "box") == "box" else None
            if b0 is None or b1 is None:
                n_miss += 1
                dp = np.zeros(4)
            else:
                dp = np.asarray(b1, float) - np.asarray(b0, float)
            dts.append(np.asarray(t1, float) - np.asarray(t0, float))
            dps.append(dp)
            views.append(v)
    dt, dp, views = np.array(dts).reshape(-1, 4), np.array(dps).reshape(-1, 4), np.array(views)
    for v in ("2CH", "4CH"):
        sel = views == v
        if sel.any():
            dt[sel] -= dt[sel].mean(0)
            dp[sel] -= dp[sel].mean(0)
    return dt, dp, n_miss, n_ref


def slope(dt, dp):
    den = float((dt * dt).sum())
    return float((dt * dp).sum() / den) if den > 0 else float("nan")


def contrast_ci(metrics, key, struct="lv", metric="r_sys_centered"):
    """(est, lo, hi) of a contrast in metrics.json ('A-B' key), None if absent / not
    interpretable."""
    node = metrics.get("contrasts", {}).get(key, {}).get(struct, {}).get(metric)
    if not node:
        return None
    if "interpretable" in node and not node["interpretable"]:
        return None
    return est_ci(node)


def edge_change_figure(panels, out_base, intervals, watermark=None, footer=None,
                       formats=("png", "svg", "pdf"), lim=None):
    """Main figure: three scatter panels (tuned VLM, detector, U-Net) and one interval panel.

    panels: [(title, role, (dt, dp) or None)] in display order; None draws a 'pending' panel.
    intervals: [(row label, (est, lo, hi) or None, kind)] for the interval panel, kind 'test' or
    'cv'; None draws 'pending'. Returns the data drawn."""
    plt = setup()
    fig = plt.figure(figsize=(15.5, 5.6))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1.15], wspace=0.32, left=0.06,
                          right=0.98, top=0.82, bottom=0.25)
    drawn = {"panels": {}, "intervals": {}}
    vals = [np.abs(x) for _, _, d in panels if d is not None for x in d]
    lim = lim or (max(float(np.percentile(np.concatenate([v.ravel() for v in vals]), 99.5)),
                      0.01) * 100 * 1.1 if vals else 5.0)
    for i, (title, role, d) in enumerate(panels):
        ax = fig.add_subplot(gs[0, i])
        _style_axis(ax, grid_axis="both")
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        ax.plot([-lim, lim], [-lim, lim], ls="--", color=MUTED, lw=1, zorder=1)
        ax.axhline(0, color=AXIS, lw=0.6, zorder=0)
        ax.axvline(0, color=AXIS, lw=0.6, zorder=0)
        ax.set_title(title, fontsize=11, color=INK, loc="left")
        if d is None:
            ax.text(0, 0, "pending\n(no predictions yet)", ha="center", va="center",
                    fontsize=11, color=MUTED, bbox=dict(fc=SURFACE, ec=AXIS, lw=0.8))
            drawn["panels"][title] = None
            ax.set_xlabel(EDGE_FIG_TEXT["x"], fontsize=8.5)
            continue
        dt, dp = d
        col = LIGHT.get(role, INK2)
        ax.scatter(dt.ravel() * 100, dp.ravel() * 100, s=7, color=col, alpha=0.55, lw=0,
                   zorder=3)
        b = slope(dt, dp)
        ax.plot([-lim, lim], [-lim * b, lim * b], color=col, lw=1.8, zorder=4)
        ax.text(0.04, 0.96, f"slope {b:.2f}", transform=ax.transAxes, va="top", ha="left",
                fontsize=11, color=col, fontweight="bold")
        ax.set_xlabel(EDGE_FIG_TEXT["x"], fontsize=8.5)
        if i == 0:
            ax.set_ylabel(EDGE_FIG_TEXT["y"], fontsize=9)
        drawn["panels"][title] = {"slope": b, "n_points": int(dt.size)}
    ax = fig.add_subplot(gs[0, 3])
    _style_axis(ax, grid_axis="x")
    ax.axvline(0, color=INK2, lw=0.9)
    ys = list(range(len(intervals)))[::-1]
    for y, (lab, ci, kind) in zip(ys, intervals):
        if ci is None:
            ax.text(0, y, "pending", ha="center", va="center", color=MUTED, fontsize=9)
            drawn["intervals"][lab] = None
            continue
        e, lo, hi = ci
        mk = "o" if kind == "test" else "D"
        ax.plot([lo, hi], [y, y], color=INK, lw=1.6)
        ax.plot([e], [y], marker=mk, color=INK, ms=6)
        drawn["intervals"][lab] = ci
    for y, (lab, _, _) in zip(ys, intervals):
        ax.text(0.02, y + 0.28, lab, transform=ax.get_yaxis_transform(), fontsize=9,
                color=INK2, va="bottom")
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Difference in slope, 95% interval\n(> 0: the first model follows more)",
                  fontsize=9)
    ax.set_title("Who follows the change more?", fontsize=11, color=INK, loc="left")
    ax.set_ylim(-0.7, len(intervals) - 0.3)
    fig.text(0.01, 0.955, EDGE_FIG_TEXT["title"], ha="left", va="top", fontsize=14, color=INK)
    fig.text(0.01, 0.10, EDGE_FIG_TEXT["dots"], fontsize=8.5, color=INK2, ha="left", va="top")
    fig.text(0.01, 0.035, footer or "", fontsize=8, color=MUTED, ha="left", va="top")
    _watermark(fig, watermark)
    files = _save(fig, out_base, formats) if formats else []
    plt.close(fig)
    drawn["files"] = files
    return drawn


# ====================================================================================================
# Final visuals (2026-11-28): the evidence figure (figures/all_patients.png) and the two-recipe clips
# (figures/clip_*.gif). Display code: every number drawn is read from the result files by the
# callers (scripts/make_figures.py, scripts/make_gif.py); nothing of the tables or of the fixed
# wording is computed here.
# ====================================================================================================
V_LIGHT = dict(
    name="light", surface="#ffffff", panel="#ffffff", ink="#0b0b0b", ink2="#52514e", muted="#898781",
    grid="#e1e0d9", axis="#c3c2b7",
    main="#2a78d6",      # VLM, LoRA on the language model only (vision tower frozen)
    vt="#eb6834",        # VLM, LoRA also on the vision tower
    comp="#3b3a37",      # detector / U-Net (context, neutral)
    prior="#a3a199", zero="#a3a199",
)
V_DARK = dict(
    name="dark", surface="#0d0d0d", panel="#0d0d0d", ink="#f0efec", ink2="#c3c2b7", muted="#898781",
    grid="#2c2c2a", axis="#383835",
    main="#3987e5", vt="#d95926", comp="#c3c2b7", prior="#6b6a65", zero="#6b6a65",
)
# on the echo frame (dark surface) the dark-mode steps are used in both themes
V_ON_FRAME = dict(main="#3987e5", vt="#d95926", ref="#ffffff", unet="#c3c2b7", prior="#898781")


def use_lato():
    """The font family of the final visuals: Lato, found through matplotlib's font manager (its
    cached list, else the system fonts it enumerates); else DejaVu Sans with a warning."""
    from matplotlib import font_manager as fm
    if not any(f.name == "Lato" for f in fm.fontManager.ttflist):
        for p in fm.findSystemFonts():
            try:
                if fm.FontProperties(fname=p).get_name() == "Lato":
                    fm.fontManager.addfont(p)
            except (OSError, RuntimeError, ValueError):
                continue
    if any(f.name == "Lato" for f in fm.fontManager.ttflist):
        return "Lato"
    print("WARNING: the font Lato was not found; using DejaVu Sans (the committed figures use Lato)")
    return "DejaVu Sans"


def _v_rc(family):
    return {"font.family": family, "font.size": 11, "axes.unicode_minus": True,
            "svg.fonttype": "none", "pdf.fonttype": 42}


def v_halo(lw=2.2, color="#000000", alpha=0.55):
    import matplotlib.patheffects as pe
    return [pe.Stroke(linewidth=lw, foreground=color, alpha=alpha), pe.Normal()]


def v_draw_frame(ax, img, crop=None):
    """Echo frame on its own black surface; crop = (x0, y0, x1, y1) in pixels or None."""
    ax.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="lanczos")
    if crop:
        ax.set_xlim(crop[0], crop[2])
        ax.set_ylim(crop[3], crop[1])
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_facecolor("#000000")


def v_draw_box(ax, box, color, lw=2.0, ls="-", z=5, with_halo=True, alpha=1.0):
    from matplotlib.patches import Rectangle
    if box is None:
        return
    x1, y1, x2, y2 = box
    r = Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=color, lw=lw, ls=ls, zorder=z,
                  joinstyle="miter", alpha=alpha)
    if with_halo:
        r.set_path_effects(v_halo(lw + 1.6))
    ax.add_patch(r)


def v_draw_contour(ax, contour, color="#ffffff", lw=1.0, alpha=0.9, z=4):
    ax.plot(contour[:, 1], contour[:, 0], color=color, lw=lw, alpha=alpha, zorder=z,
            solid_capstyle="round")


def lv_contour(mask):
    """The dataset's LV outline: the longest iso-contour at 0.5 of mask label 1, (row, col)."""
    from skimage import measure
    return max(measure.find_contours((mask == 1).astype(float), 0.5), key=len)


FIG_WD, FIG_HD, FIG_S = 838, 764, 2   # displayed width and height in pixels, drawn at twice that size


def all_patients_figure(nums, scatter, cases, out_path):
    """The evidence figure (drawn for a page that shows it at 838 px; saved at twice that size). nums: numbers
    read from the result files (load_figure_numbers); scatter: {arm: {(pid, view): (reference mm, box-derived mm)}}
    per test view for vlm_a_ep6, vlm_a_vt_ep6, detector and unet (excursion_by_view); cases: the contents of
    figures/cases.json (the two clip views are ringed). Checked here: the two reading lines
    (check_reading_lines); each panel's mean absolute error equals the analysis value; bias, SD and limits of
    agreement read from posthoc/agreement equal those of the plotted points (to 1e-9); the baseline's likewise.
    Returns out_path."""
    import matplotlib.pyplot as plt
    check_reading_lines(nums)
    family = use_lato()
    with plt.rc_context(_v_rc(family)):
        return _all_patients(V_DARK, nums, scatter, cases, out_path, plt)


def check_reading_lines(nums):
    """The two reading lines of the evidence figure say: (1) on the test set the main recipe is not separated
    from the other three (U-Net, detector and vision-tower run, each minus main recipe, centered R_sys: interval
    includes 0, lo <= 0 <= hi); (2) in cross-validation all three followed more (intervals above 0). Raises if
    either does not hold."""
    c = nums["contrasts_r_sys_centered"]
    for k in ("unet-main", "detector-main", "vt-main"):
        e, lo, hi = c["test"][k]
        if not (lo <= 0 <= hi):   # an interval end equal to 0 counts as including 0 (PRESPEC)
            raise ValueError(f"test-set reading line does not hold: {k} interval [{lo}, {hi}] excludes 0")
        e, lo, hi = c["cv"][k]
        if not lo > 0:
            raise ValueError(f"cross-validation reading line does not hold: {k} lower bound {lo} <= 0")


RING_LABEL_OFFSETS = ((9, 0), (9, 9), (9, -9), (9, 16), (9, -16), (9, 24), (9, -24), (-9, 0), (-9, 9), (-9, -9), (0, 16), (0, -16),
                      (9, 32), (9, -32), (-9, 16), (-9, -16), (-9, 24), (-9, -24), (9, 40), (9, -40), (-9, 32), (-9, -32))


def _place_ring_label(fig, R, ax, lab, x, y, lines_y, rings, T, ring_pt=58 ** 0.5, margin=1.0):
    """Annotate a ring at the first offset (points) where the label touches none of the horizontal lines lines_y
    (data units), none of the rings and stays inside the panel; raises if no offset fits."""
    pb = ax.get_window_extent(R)
    r_px = (ring_pt / 2 + 1.1) * fig.dpi / 72
    lines = [ax.transData.transform((0, v))[1] for v in lines_y]
    centers = [ax.transData.transform((rx, ry)) for rx, ry in rings]
    for dx, dy in RING_LABEL_OFFSETS:
        ann = ax.annotate(lab, (x, y), xytext=(dx, dy), textcoords="offset points", color=T["ink"], fontsize=10.5 * 0.72,
                          ha="left" if dx >= 0 else "right", va="center", path_effects=v_halo(lw=1.6), zorder=9)
        bb = ann.get_window_extent(R)
        x0, x1, y0, y1 = bb.x0 - margin, bb.x1 + margin, bb.y0 - margin, bb.y1 + margin
        ok = pb.x0 <= x0 and x1 <= pb.x1 and pb.y0 <= y0 and y1 <= pb.y1
        ok = ok and not any(y0 <= ly <= y1 for ly in lines)
        ok = ok and not any((max(x0, min(cx, x1)) - cx) ** 2 + (max(y0, min(cy, y1)) - cy) ** 2 <= r_px ** 2 for cx, cy in centers)
        if ok:
            return ann
        ann.remove()
    raise ValueError(f"no place for the label '{lab}' that touches no line and no ring")


def check_agreement(nums, scatter):
    """The plotted points against the result files: mean absolute error (metrics.json), bias, SD and limits
    (posthoc/agreement): bias, SD, the half-width 1.96 SD printed under each panel and the limits, for the four
    models and the average-rise baseline. Returns the plotted rows."""
    rows, A = {}, nums["agreement"]
    for k, arm in (("main", "vlm_a_ep6"), ("vt", "vlm_a_vt_ep6"), ("detector", "detector"), ("unet", "unet")):
        keys = sorted(scatter[arm])
        et = np.array([scatter[arm][q][0] for q in keys])
        ep = np.array([scatter[arm][q][1] for q in keys])
        d = ep - et
        if abs(np.abs(d).mean() - nums["mae"][arm]["est"]) > 1e-9:
            raise ValueError(f"{arm}: the panel's mean absolute error differs from the analysis value")
        a = A["arms"][arm]
        for name, got, want in (("bias", d.mean(), a["bias_mm"]), ("SD", d.std(ddof=1), a["sd_mm"]),
                                ("half-width", 1.96 * d.std(ddof=1), a["half_width_mm"]),
                                ("lower limit", d.mean() - 1.96 * d.std(ddof=1), a["limits_mm"][0]),
                                ("upper limit", d.mean() + 1.96 * d.std(ddof=1), a["limits_mm"][1])):
            if abs(got - want) > 1e-9:
                raise ValueError(f"{arm}: {name} of the plotted points {got!r} differs from posthoc/agreement {want!r}")
        rows[k] = (keys, et, ep)
    keys, et0, _ = rows["main"]
    db = np.array([A["average_rise_baseline"]["constants_mm"][q[1]] for q in keys]) - et0
    b = A["average_rise_baseline"]
    for name, got, want in (("bias", db.mean(), b["bias_mm"]), ("SD", db.std(ddof=1), b["sd_mm"]),
                            ("half-width", 1.96 * db.std(ddof=1), b["half_width_mm"]),
                            ("lower limit", db.mean() - 1.96 * db.std(ddof=1), b["limits_mm"][0]),
                            ("upper limit", db.mean() + 1.96 * db.std(ddof=1), b["limits_mm"][1]),
                            ("mean absolute error", np.abs(db).mean(), nums["baseline"]["mae"]["est"])):
        if abs(got - want) > 1e-9:
            raise ValueError(f"average-rise baseline: {name} {got!r} differs from the result files {want!r}")
    if abs(-et0.mean() - A["image_blind_box"]["bias_mm"]) > 1e-9:
        raise ValueError("image-blind box: bias differs from posthoc/agreement")
    if abs(et0.mean() - nums["excursion_truth_mean_mm"]["vlm_a_ep6"][0]) > 1e-9:
        raise ValueError("the typical rise differs from results/test/metrics.json")
    return rows


def _all_patients(T, nums, scatter, cases, out_path, plt):
    rows = check_agreement(nums, scatter)
    A = nums["agreement"]
    WD, HD, S = FIG_WD, FIG_HD, FIG_S
    fig = plt.figure(figsize=(WD / 100, HD / 100), dpi=100 * S, facecolor=T["surface"])
    R = fig.canvas.get_renderer()
    ML, MR, LW = 20, 14, 152
    CW = (WD - ML - LW - MR) / 5.0
    X = [ML + LW + i * CW for i in range(5)]
    KEYS = ["main", "vt", "detector", "unet"]
    ARM = {"main": "vlm_a_ep6", "vt": "vlm_a_vt_ep6", "detector": "detector", "unet": "unet"}
    COL = {"main": T["main"], "vt": T["vt"], "detector": T["comp"], "unet": T["comp"]}
    MK = {"main": "o", "vt": "o", "detector": "D", "unet": "s"}
    MINUS = "−"
    over = []

    def sgn(v, f="%+.1f"):
        return (f % v).replace("-", MINUS)

    def num(v, f="%.2f"):
        return (f % v).replace("-", MINUS)

    def tx(x, y, s, px, color=None, weight="normal", va="top", ha="left", style="normal", ls=1.2):
        return fig.text(x / WD, 1 - y / HD, s, fontsize=px * 0.72, color=color or T["ink"], fontweight=weight, va=va, ha=ha,
                        fontstyle=style, linespacing=ls)

    def wpx(t):
        return t.get_window_extent(R).width / S

    def fits(t, room, what):
        if wpx(t) > room:
            over.append("%s: %.0f > %.0f px" % (what, wpx(t), room))

    def rule(y, x0=ML, x1=WD - MR):
        fig.add_artist(plt.Line2D([x0 / WD, x1 / WD], [1 - y / HD, 1 - y / HD], color=T["axis"], lw=0.7))

    def label(y, title, desc):
        tx(ML, y, title, 12.5, weight="heavy", ls=1.1)
        n = title.count("\n") + 1
        d = tx(ML, y + 3 + 15 * n, desc, 10.5, color=T["ink2"])
        fits(d, LW - 8, title)

    def numrow(yb, vals, big=18, fmt="%.2f", unit=""):
        for k, x in zip(KEYS, X):
            v = vals[k]
            t = tx(x, yb, num(v[0], fmt) + unit, big, weight="heavy", va="baseline")
            if len(v) == 3:
                c = tx(x + wpx(t) + 5, yb, "[%s, %s]" % (num(v[1], fmt), num(v[2], fmt)), 10.5, color=T["ink2"], va="baseline")
                fits(c, CW - 4 - wpx(t) - 5, "interval " + k)

    # title and column heads
    tx(ML, 11, "All 50 test patients, all models", 20, weight="heavy")
    s = tx(ML, 38, "Analysis fixed in advance; the test set was run once. Cross-validation: 5 folds over the 400 training patients. Left-ventricle box.", 11.5, color=T["ink2"])
    fits(s, WD - ML - MR, "subtitle")
    HEADS = [("Fine-tuned VLM", "LoRA on language model", "the main recipe", T["main"]), ("Fine-tuned VLM", "+ LoRA on vision tower", "secondary analysis, 2 runs", T["vt"]),
             ("Detector", "same box labels", "", T["comp"]), ("U-Net", "trained on masks", "", T["comp"]), ("Image-blind box", "one fixed box per view", "", T["muted"])]
    for (name, sub, third, col), x in zip(HEADS, X):
        fig.add_artist(plt.Line2D([x / WD, (x + 18) / WD], [1 - 66 / HD, 1 - 66 / HD], color=col, lw=3.0, solid_capstyle="round"))
        tx(x, 72, name, 14, weight="heavy")
        fits(tx(x, 91, sub, 10.8, color=T["ink2"]), CW - 3, sub)
        if third:
            fits(tx(x, 105, third, 9.8, color=T["ink2"]), CW - 3, third)
    y = 123
    rule(y)

    # WHERE
    label(y + 8, "WHERE", "mean IoU, test set")
    numrow(y + 30, {k: (nums["test"][k]["mean_iou"][0],) for k in KEYS}, big=20)
    tx(X[4], y + 30, num(nums["test"]["prior"]["mean_iou"][0]), 20, color=T["ink2"], weight="heavy", va="baseline")
    y += 45
    rule(y)

    # HOW MUCH: points with 95% interval bars (filled: test set; hollow: cross-validation)
    c = nums["contrast_unet_main_r_sys_centered"]
    cc = nums["contrasts_r_sys_centered"]["cv"]
    S1 = "Test set: the main recipe is not separated from the other three (U-Net minus main recipe %s [%s, %s])." % (num(c[0], "%.3f"), num(c[1], "%.3f"), num(c[2], "%.3f"))
    S2 = "Cross-validation: all three followed more than the main recipe (by %s post hoc, %s, %s; intervals above 0)." % (num(cc["vt-main"][0], "%.3f"), num(cc["detector-main"][0], "%.3f"), num(cc["unet-main"][0], "%.3f"))
    label(y + 8, "HOW MUCH", "share of the patient-specific\npart of the change followed")
    CT, CH = y + 10, 104
    ax = fig.add_axes([X[0] / WD, 1 - (CT + CH) / HD, 4 * CW / WD, CH / HD], facecolor=T["surface"])
    YLO, YHI = 0.40, 0.96
    for k in KEYS:
        for v in (nums["test"][k]["r_sys_centered"], nums["cv"][k]):
            if not (YLO <= v[1] and v[2] <= YHI):
                raise ValueError(f"{k}: an interval leaves the axis of the HOW MUCH row")
    for g in (0.5, 0.6, 0.7, 0.8, 0.9):
        ax.axhline(g, color=T["grid"], lw=0.5, zorder=1)
    DX = 0.19
    for i, k in enumerate(KEYS):
        for j, (v, filled) in enumerate(((nums["test"][k]["r_sys_centered"], True), (nums["cv"][k], False))):
            xc = i + 0.5 + (-DX if j == 0 else DX) - 0.08
            ax.plot([xc, xc], [v[1], v[2]], color=COL[k], lw=2.6 if filled else 1.6, solid_capstyle="round", zorder=3)
            ax.scatter([xc], [v[0]], s=34, marker="o", facecolor=COL[k] if filled else T["surface"], edgecolor="#ffffff" if filled else COL[k], linewidth=0.9 if filled else 1.6, zorder=4)
            ax.annotate(num(v[0]), (xc, v[0]), xytext=(6, 0), textcoords="offset points", color=T["ink"], fontsize=(13.5 if filled else 12) * 0.72, fontweight="heavy" if filled else "bold", va="center", zorder=5)
    # only this value is post hoc: the cross-validation of the vision-tower recipe was planned after the test results
    ax.annotate("post hoc", (1.5 + DX - 0.08, nums["cv"]["vt"][0]), xytext=(6, -6.5), textcoords="offset points", color=T["ink2"], fontsize=9.8 * 0.72, fontstyle="italic", ha="left", va="top")
    ax.set_xlim(0, 4)
    ax.set_ylim(YLO, YHI)
    ax.set_yticks([0.5, 0.7, 0.9])
    ax.set_xticks([])
    ax.tick_params(colors=T["muted"], labelsize=10 * 0.72, length=0, pad=2)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ly = y + 64
    for j, (txt, filled) in enumerate((("test set, 50 patients", True), ("cross-validation, 400\n(secondary analysis)", False))):
        yy = ly + j * 17
        fig.add_artist(plt.Line2D([(ML + 5) / WD], [1 - (yy + 6.5) / HD], marker="o", markersize=5.2, markerfacecolor=T["ink2"] if filled else T["surface"], markeredgecolor=T["ink2"], markeredgewidth=1.1, lw=0))
        tx(ML + 14, yy, txt, 10.5, color=T["ink2"])
    tx(ML + 5 - 3.5, ly + 49, "bars: 95% intervals", 10.5, color=T["ink2"])
    z = tx(X[4], CT + CH / 2 + 6, "0", 18, color=T["ink2"], weight="heavy", va="baseline")
    tx(X[4] + wpx(z) + 5, CT + CH / 2 + 6, "by construction", 10.5, color=T["ink2"], va="baseline")
    fits(tx(X[0], CT + CH + 6, S1, 11.2), WD - MR - X[0], "S1")
    fits(tx(X[0], CT + CH + 22, S2, 11.2), WD - MR - X[0], "S2")
    y = CT + CH + 44
    rule(y)

    # AGREEMENT WITH THE REFERENCE: Bland-Altman panels
    truth_mean = nums["excursion_truth_mean_mm"]["vlm_a_ep6"][0]
    PT, PH, PW = y + 12, 158, CW - 12
    tx(ML, y + 8, "AGREEMENT WITH\nTHE REFERENCE", 12.5, weight="heavy", ls=1.1)
    tx(ML, y + 40, "post hoc; chosen for display\nafter the results", 10.5, color=T["ink2"], style="italic")
    tx(ML, y + 72, "Rise of the box's bottom\nedge, ED→ES (box-derived;\ntypical rise %.1f mm).\n\nOne dot per test view:\nbox-derived minus\nreference (y) against\nthe reference (x).\nBand: 95%% limits of\nagreement." % truth_mean, 10.5, color=T["ink2"])
    LIM, LO_A, HI_A = 17.0, -3.0, 18.5
    BASE_LIM = tuple(A["average_rise_baseline"]["limits_mm"])
    RINGS = ((cases["lowest"]["pid"], cases["lowest"]["view"], "top clip", (1.9, 0.0)),
             (cases["median"]["pid"], cases["median"]["view"], "median clip", (1.6, -3.4)))
    for k, x in zip(KEYS, X):
        keys, et, ep = rows[k]
        d = ep - et
        a = A["arms"][ARM[k]]
        bias, sd = a["bias_mm"], a["sd_mm"]
        ax = fig.add_axes([x / WD, 1 - (PT + PH) / HD, PW / WD, PH / HD], facecolor=T["surface"])
        col = COL[k]
        ax.axhspan(bias - 1.96 * sd, bias + 1.96 * sd, color=col, alpha=0.20, lw=0)
        for yy in (bias - 1.96 * sd, bias + 1.96 * sd):
            ax.axhline(yy, color=col, lw=1.1, alpha=0.95)
        ax.axhline(0, color=T["ink2"], lw=0.7, ls=(0, (4, 3)))
        for yy in BASE_LIM:   # the same limits for giving every patient the average rise (post hoc)
            ax.axhline(yy, color="#ffffff", lw=1.3, ls=(0, (1.2, 1.6)), zorder=3.5)
        yv, ylo, yhi = d, -LIM, LIM
        ax.set_yticks([-10, 0, 10])
        pad = 0.04 * (yhi - ylo)
        inr = (yv >= ylo + pad) & (yv <= yhi - pad)
        ax.scatter(et[inr], yv[inr], s=10.5, marker=MK[k], color=col, edgecolor=T["surface"], linewidth=0.35, zorder=3)
        for xx, yy in zip(et[~inr], yv[~inr]):
            up = yy > yhi - pad
            ax.scatter([xx], [yhi - pad if up else ylo + pad], s=14, marker="^" if up else "v", color=col, zorder=3)
        ring_xy = []
        if k in ("main", "vt"):
            for pid, view, lab, off in RINGS:
                i = keys.index((pid, view))
                yy = min(max(yv[i], ylo + pad), yhi - pad)
                ax.scatter([et[i]], [yy], s=58, facecolor="none", edgecolor="#ffffff", linewidth=1.1, zorder=4)
                ring_xy.append((lab, et[i], yy))
        ax.set_xlim(LO_A, HI_A)
        ax.set_ylim(ylo, yhi)
        if k == "main":   # labels of the two rings, placed where they touch no line and no ring
            lines_y = [bias - 1.96 * sd, bias + 1.96 * sd, *BASE_LIM, 0.0]
            for lab, xx, yy in ring_xy:
                _place_ring_label(fig, R, ax, lab, xx, yy, lines_y, [(x_, y_) for _, x_, y_ in ring_xy], T)
        ax.set_xticks([0, 5, 10, 15])
        ax.tick_params(colors=T["muted"], labelsize=10 * 0.72, length=0, pad=2)
        ax.grid(color=T["grid"], lw=0.5)
        for sp in ax.spines.values():
            sp.set_visible(False)
        if k != "main":
            ax.set_yticklabels([])
        ax.set_xlabel("reference (mm)", color=T["ink2"], fontsize=10.5 * 0.72, labelpad=1.5)
        yb = PT + PH + 52
        tx(x, yb, "±%.1f mm" % a["half_width_mm"], 18, weight="heavy", va="baseline")
        tx(x, yb + 6, "bias %s mm" % sgn(bias), 10.5, color=T["ink2"])
        tx(x, yb + 20, "mean abs. error %.2f mm" % nums["mae"][ARM[k]]["est"], 10.5, color=T["ink2"])
    b = A["average_rise_baseline"]
    yb = PT + PH + 52
    tx(ML, yb, "limits of agreement", 11, color=T["ink2"], va="baseline")
    tx(X[4], PT, "This box does not\nmove, so it misses the\nwhole rise (bias %s mm)." % sgn(A["image_blind_box"]["bias_mm"]), 10.8, color=T["ink2"])
    # the average-rise baseline: its sentence ends directly above its values, set off by a thin rule
    bt = tx(X[4], yb - 19, "Dotted lines: the limits\nif every patient is given\nthe average rise (post hoc)", 10.8, color=T["ink2"], va="bottom")
    top = HD - bt.get_window_extent(R).y1 / S                       # displayed pixels from the top of the canvas
    fig.add_artist(plt.Line2D([X[4] / WD, (X[4] + 26) / WD], [1 - (top - 8) / HD, 1 - (top - 8) / HD], color="#ffffff", lw=1.3,
                              ls=(0, (1.2, 1.6))))
    rule(top - 18, X[4], X[4] + PW)
    tx(X[4], yb, "±%.1f mm" % b["half_width_mm"], 18, color=T["ink2"], weight="heavy", va="baseline")
    tx(X[4], yb + 6, "bias %s mm" % sgn(b["bias_mm"]), 10.5, color=T["ink2"])
    tx(X[4], yb + 20, "mean abs. error %.2f mm" % nums["baseline"]["mae"]["est"], 10.5, color=T["ink2"])
    y = yb + 42
    rule(y)

    # CORRELATION WITH EJECTION FRACTION (box-area change, box-derived, against the dataset's EF)
    label(y + 8, "CORRELATION WITH\nEJECTION FRACTION", "box-area change (box-derived)\nvs dataset EF, 50 patients")
    numrow(y + 38, {k: nums["ef_spearman"][ARM[k]] for k in KEYS})
    tx(X[4], y + 38, "reference boxes: %.2f" % nums["ef_spearman_reference"], 10.5, color=T["ink2"], va="baseline")
    y += 68
    rule(y)
    label(y + 8, "FRAME-TO-FRAME JITTER", "bottom edge within a clip,\n%d clips (post hoc)" % nums["jitter"]["n_clips"])
    numrow(y + 38, {k: (nums["jitter"]["bottom_mm"][ARM[k]],) for k in KEYS}, unit=" mm")
    tx(X[4], y + 38, "reference boxes: %.2f mm" % nums["jitter"]["bottom_mm"]["reference"], 10.5, color=T["ink2"], va="baseline")
    y += 53
    rule(y)
    f1 = tx(ML, y + 7, "Brackets and bars: 95% intervals (patient-level bootstrap). Post hoc: planned or computed after the test results were known. Detector and U-Net: seed 0.", 10, color=T["muted"])
    f2 = tx(ML, y + 21, "The three lower rows were chosen for display after the results; the values of the EF row are pre-specified. Box-derived values are not MAPSE or EF.", 10, color=T["muted"])
    f3 = tx(ML, y + 35, "Rings: the views of the two clips. Jitter: %d good-quality four-chamber clips. Data: CAMUS (Leclerc et al., IEEE TMI 2019), CC BY-NC-SA 4.0." % nums["jitter"]["n_clips"], 10, color=T["muted"])
    fits(f3, WD - ML - MR, "f3")
    fits(f1, WD - ML - MR, "f1")
    fits(f2, WD - ML - MR, "f2")
    if over:
        raise ValueError("text overflows its room: " + "; ".join(over))
    if y + 50 > HD:
        raise ValueError(f"the content ends at {y + 50} px, below the canvas ({HD} px)")
    fig.savefig(out_path, dpi=100 * S, facecolor=T["surface"])
    plt.close(fig)
    return out_path


CLIP_PICK = {
    "lowest": "Worst case of the main recipe (blue): lowest share of the change followed among {n} good-quality four-chamber "
              "test views. Median case and all {n_patients} test patients: below.",
    "median": "Median case of the main recipe (blue) among {n} good-quality four-chamber test views, chosen by a rule fixed "
              "before the test run.",
}
CLIP_MAIL_PICK = {
    "lowest": "Worst case of the blue recipe among {n} test views (chosen after the results); all {n_patients} test patients at the link.",
    "median": "Median case of the blue recipe among {n} test views, chosen by a rule fixed before the test run.",
}
CLIP_TITLE = "Does a fine-tuned VLM's box follow the heart?"
CLIP_TITLE_PX = 60        # height of the title line of the page clip; the page version leaves it out
CLIP_TOL_MM = 2e-3
CLIP_LEGEND = ("shaded: where the two boxes differ     dashed: reference box     thin white line: reference outline     "
               "dotted: the model's bottom edge at end-diastole     arrows: travel of the bottom edge since end-diastole (white: reference)")


def clip_share_text(v):
    """A share as a whole percentage with a typographic minus."""
    return ("−" if round(100 * v) < 0 else "") + "%d%%" % abs(round(100 * v))


def clip_view_numbers(data, arms, pid, view, case_entry, jitter_csv):
    """The numbers printed in a clip, from the analysis objects of the test analysis (scripts/analyze.py Data,
    Arm; fth.metrics) for the view's end-diastolic and end-systolic test frames: the bottom-edge excursion of the
    reference box and of the two VLMs (view_rise), the share of the change followed over the four edges
    (fth.metrics.per_view_ratio, the statistic of the case rule; VLM-A's must equal figures/cases.json), the IoU of
    the end-systolic test frame (fth.metrics.frame_iou), the gap at the end of the travel graph (difference of the
    excursions), and the jitter of the bottom edge from posthoc/clip_jitter (per-clip CSV)."""
    import csv as _csv
    from . import metrics as M
    rise = view_rise(data, arms, pid, view)
    fe = next(f for f in data.frames if f["fkey"] == f"{pid}_{view}_ED")
    fs = next(f for f in data.frames if f["fkey"] == f"{pid}_{view}_ES")
    t0, t1 = fe["ref"]["lv"], fs["ref"]["lv"]
    share, iou_es = {}, {}
    for k, arm in (("main", "vlm_a_ep6"), ("vt", "vlm_a_vt_ep6")):
        _, b0 = arms[arm].get(fe["fkey"], "lv")
        _, b1 = arms[arm].get(fs["fkey"], "lv")
        dp, _ = M.pred_delta(b0, b1)
        share[k] = float(M.per_view_ratio(dp, M.delta(t0, t1)))
        iou_es[k] = float(M.frame_iou(b1, t1))
    if (case_entry["pid"], case_entry["view"]) != (pid, view) or abs(case_entry["ratio_vlm_a_ep6"] - share["main"]) > 1e-9:
        raise ValueError(f"{pid} {view}: the share followed by VLM-A differs from figures/cases.json")
    jit = {}
    for r in _csv.DictReader(open(jitter_csv)):
        if (r["patient"], r["view"]) == (pid, view) and r["model"] in ("vlm_a_ep6", "vlm_a_vt_ep6"):
            jit["main" if r["model"] == "vlm_a_ep6" else "vt"] = float(r["bottom_edge_mm"])
    if set(jit) != {"main", "vt"}:
        raise ValueError(f"{pid} {view}: no jitter row in {jitter_csv}")
    return {"pid": pid, "view": view, "rise": rise, "share": share, "iou_es": iou_es, "jitter": jit,
            "gap": {k: abs(rise[k] - rise["ref"]) for k in ("main", "vt")}}


def check_clip_against_analysis(clip, rise, tol=CLIP_TOL_MM):
    """The clip's first and last frames are the view's test frames, so their boxes must give the analysis values
    of the bottom-edge excursion (rise: {'ref', 'main', 'vt'} in mm); raises otherwise."""
    for k, b in (("ref", clip["ref"]), ("main", clip["boxes"]["main"]), ("vt", clip["boxes"]["vt"])):
        if b[0] is None or b[-1] is None:
            raise ValueError(f"clip {k}: no box at end-diastole or end-systole")
        got = (b[0][3] - b[-1][3]) * clip["mm_y"]
        if not abs(got - rise[k]) < tol:
            raise ValueError(f"clip {k}: the first and last frames give a bottom-edge excursion of {got:.4f} mm, "
                             f"the analysis {rise[k]:.4f} mm (tolerance {tol} mm)")


def clip_jitter_of(clip, key):
    """Jitter of the bottom edge of a clip series (posthoc/clip_jitter definition)."""
    y = np.array([b[3] for b in clip["boxes"][key]], float) * clip["mm_y"]
    d2 = y[2:] - 2 * y[1:-1] + y[:-2]
    return float(np.sqrt(np.mean(d2 ** 2) / 6.0))


def _clip_geometry(clip, nv):
    """Checks and the quantities shared by the page and the mail clip: travel curves (up = toward the apex) and
    their axis range. Raises if a frame lacks a box, if the first and last frames do not give the analysis values,
    if the gap at the end of the graph is not the difference of the excursions, or if the jitter differs from the
    per-clip CSV."""
    missing_ref = [i for i, b in enumerate(clip["ref"]) if b is None]
    if missing_ref:
        raise ValueError(f"clip: no reference box in frame(s) {missing_ref} (ED->ES order); every frame needs one")
    for k in ("main", "vt"):
        if any(b is None for b in clip["boxes"][k]):
            raise ValueError(f"clip {k}: a frame without a box; this clip design needs a box in every frame")
    rise = nv["rise"]
    check_clip_against_analysis(clip, rise)
    MM = clip["mm_y"]
    ref, boxes = clip["ref"], clip["boxes"]
    pos = {k: np.array([(ref[0][3] - b[3]) * MM for b in v]) for k, v in (("ref", ref), ("main", boxes["main"]), ("vt", boxes["vt"]))}
    cur = {k: v - v[0] for k, v in pos.items()}   # travel since the curve's own end-diastolic frame
    for k in cur:
        if abs(cur[k][-1] - rise[k]) >= CLIP_TOL_MM:
            raise ValueError(f"clip {k}: the end of the travel curve differs from the analysis excursion")
    for k in ("main", "vt"):
        if abs(abs(cur[k][-1] - cur["ref"][-1]) - nv["gap"][k]) >= 2 * CLIP_TOL_MM:
            raise ValueError(f"clip {k}: the gap at the end of the graph differs from the difference of the excursions")
        if abs(clip_jitter_of(clip, k) - nv["jitter"][k]) > 1e-9:
            raise ValueError(f"clip {k}: the jitter of the shown clip differs from posthoc/clip_jitter")
    lo, hi = min(v.min() for v in cur.values()), max(v.max() for v in cur.values())
    return cur, (lo - 0.16 * (hi - lo), hi + 0.16 * (hi - lo))


def _shade(ax, b, r, color, crop, alpha=0.34, S=4):
    """Shade the area that belongs to exactly one of the two boxes (what the IoU counts against the model)."""
    from matplotlib.colors import to_rgb
    x0, y0, x1, y1 = crop
    w, h = int((x1 - x0) * S), int((y1 - y0) * S)
    X, Y = np.meshgrid(x0 + (np.arange(w) + 0.5) / S, y0 + (np.arange(h) + 0.5) / S)
    ina = (X >= b[0]) & (X <= b[2]) & (Y >= b[1]) & (Y <= b[3])
    inb = (X >= r[0]) & (X <= r[2]) & (Y >= r[1]) & (Y <= r[3])
    rgba = np.zeros((h, w, 4))
    rgba[..., :3] = to_rgb(color)
    rgba[..., 3] = (ina ^ inb) * alpha
    xl, yl = ax.get_xlim(), ax.get_ylim()
    ax.imshow(rgba, extent=(x0, x1, y1, y0), zorder=5, interpolation="nearest")
    ax.set_xlim(xl)
    ax.set_ylim(yl)


def panel_text_overlaps(fig, ax, boxes, contour, segments=None, margin_px=1.0):
    """Texts of an echo panel that touch a box edge or the outline, in display pixels: [(text, what)]. boxes:
    {name: [x1, y1, x2, y2] in data pixels}; segments: {name: (x1, x2, y)} horizontal edges drawn alone (the
    model's bottom edge at end-diastole); contour: outline points (row, col) as drawn (+0.5). Only the parts of
    the edges and of the outline inside the panel count."""
    fig.canvas.draw()
    R = fig.canvas.get_renderer()
    clip = ax.get_window_extent(R)
    pts = {}
    for name, b in boxes.items():
        if b is None:
            continue
        x1, y1, x2, y2 = b
        t = np.linspace(0, 1, 400)
        segs = [(x1 + (x2 - x1) * t, np.full_like(t, y1)), (x1 + (x2 - x1) * t, np.full_like(t, y2)),
                (np.full_like(t, x1), y1 + (y2 - y1) * t), (np.full_like(t, x2), y1 + (y2 - y1) * t)]
        pts[name] = ax.transData.transform(np.concatenate([np.stack(sg, 1) for sg in segs]))
    for name, (x1, x2, y) in (segments or {}).items():
        t = np.linspace(0, 1, 400)
        pts[name] = ax.transData.transform(np.stack([x1 + (x2 - x1) * t, np.full_like(t, y)], 1))
    c = np.asarray(contour, float)
    if len(c):
        pts["outline"] = ax.transData.transform(np.stack([c[:, 1], c[:, 0]], 1))
    out = []
    for txt in ax.texts:
        if not txt.get_text().strip() or not txt.get_visible():
            continue
        bb = txt.get_window_extent(R)
        for name, p in pts.items():
            inside_panel = (p[:, 0] >= clip.x0) & (p[:, 0] <= clip.x1) & (p[:, 1] >= clip.y0) & (p[:, 1] <= clip.y1)
            hit = ((p[:, 0] >= bb.x0 - margin_px) & (p[:, 0] <= bb.x1 + margin_px) &
                   (p[:, 1] >= bb.y0 - margin_px) & (p[:, 1] <= bb.y1 + margin_px) & inside_panel)
            if hit.any():
                out.append((txt.get_text(), name))
    return out


def two_recipe_clip_frames(clip, nv, pick_line, title=False):
    """The frames of the page clip of two recipes, end state first. clip: clip_inputs (frames in ED->ES order,
    reference boxes and outlines, the boxes of the two VLMs, pixel spacing); nv: clip_view_numbers; pick_line: how
    the clip was chosen (CLIP_PICK); title: draw the title line (the page version leaves it out, the page carries
    the title). Every printed number is an analysis value of the view or the jitter of posthoc/clip_jitter.
    Returns [PIL images]: the end state, then end-diastole to the frame before end-systole."""
    import matplotlib.pyplot as plt
    cur, yl = _clip_geometry(clip, nv)
    family = use_lato()
    with plt.rc_context(_v_rc(family)):
        return _two_recipe(clip, nv, cur, yl, pick_line, title, plt)


def _two_recipe(clip, nv, CUR, YL, PICK, title, plt):
    from matplotlib.patches import FancyArrowPatch
    from PIL import Image
    T = V_DARK
    frames, ref, boxes, cont = clip["frames"], clip["ref"], clip["boxes"], clip["contours"]
    N = len(frames)
    TOP = 0 if title else CLIP_TITLE_PX
    W, H, DPI = 12, 9.74 - TOP / 100, 100
    PW = 0.45
    XS = {"main": 0.03, "vt": 0.52}
    COL = {"main": T["main"], "vt": T["vt"]}
    ONF = {"main": V_ON_FRAME["main"], "vt": V_ON_FRAME["vt"]}
    HEAD = {"main": "LoRA on the language model", "vt": "+ LoRA on the vision tower"}
    TAG = {"main": "the main recipe", "vt": "secondary analysis, 2 runs"}
    SHR, IOU, NOISE, ERR = nv["share"], nv["iou_es"], nv["jitter"], nv["gap"]
    FIND = ("Share of the reference box's change from end-diastole to end-systole that the model's box follows (four edges): blue %s, orange %s."
            % (clip_share_text(SHR["main"]), clip_share_text(SHR["vt"])))
    LEGEND = CLIP_LEGEND

    def fy(px):
        return 1.0 - (px - TOP) / (H * DPI)

    E_TOP, E_BOT = 202, 642
    S_TOP, S_BOT = 716, 880
    ASP = (PW * W * DPI) / (E_BOT - E_TOP)
    allb = np.array(ref + boxes["main"] + boxes["vt"])
    cx, cy = (allb[:, 0].min() + allb[:, 2].max()) / 2, (allb[:, 1].min() + allb[:, 3].max()) / 2
    ch = (allb[:, 3].max() - allb[:, 1].min()) + 40
    cw = ch * ASP
    cx += 0.15 * cw  # boxes a little left of center: room for the numbers and the arrows on the right
    CROP = (cx - cw / 2, cy - ch / 2, cx + cw / 2, cy + ch / 2)
    X_MODEL = allb[:, 2].max() + 24  # model arrow, right of every box
    X_REF = X_MODEL + 34  # reference arrow, next to it

    def travel(ax, x, y0, y1, color, lw, name=None):
        t, = ax.plot([x - 9, x + 9], [y0, y0], color=color, lw=lw * 0.8, zorder=9, solid_capstyle="butt")
        t.set_path_effects(v_halo(lw + 1.2))
        if abs(y1 - y0) >= 3:
            a = FancyArrowPatch((x, y0), (x, y1), arrowstyle="-|>", mutation_scale=22, lw=lw, color=color, zorder=10, shrinkA=0, shrinkB=0)
            a.set_path_effects(v_halo(lw + 1.6))
            ax.add_patch(a)
        if name:
            ax.text(x, max(y0, y1) + 9, name, color="#ffffff", fontsize=11.5, fontweight="bold", ha="center", va="top", zorder=11,
                    path_effects=v_halo(3))

    def fit(fig, t, max_px):
        fig.canvas.draw()
        while t.get_window_extent().width > max_px and t.get_fontsize() > 8:
            t.set_fontsize(t.get_fontsize() - 0.2)
            fig.canvas.draw()

    def render(i, full=False):
        fig = plt.figure(figsize=(W, H), dpi=DPI, facecolor=T["surface"])

        def txt(x, ypx, s, **kw):
            kw.setdefault("ha", "left")
            kw.setdefault("va", "center")
            return fig.text(x, fy(ypx), s, **kw)

        full_w = (1 - 0.06) * W * DPI
        if title:
            txt(0.03, 46, CLIP_TITLE, fontsize=30, fontweight="heavy", color=T["ink"])
        fit(fig, txt(0.03, 93, FIND, fontsize=13.2, color=T["ink"]), full_w)
        fit(fig, txt(0.03, 120, PICK, fontsize=12.6, color=T["ink"]), full_w)
        upto = N - 1 if full else i
        end = full or i == N - 1
        fit(fig, txt(0.03, 662, LEGEND, fontsize=10.6, color=T["ink2"]), full_w)
        for key in ("main", "vt"):
            x0 = XS[key]
            fig.add_artist(plt.Line2D([x0, x0 + 0.026], [fy(172), fy(172)], color=COL[key], lw=5.5, solid_capstyle="round",
                                      transform=fig.transFigure))
            hh = txt(x0 + 0.036, 172, HEAD[key], fontsize=18, fontweight="bold", color=T["ink"])
            fig.canvas.draw()
            hx = hh.get_window_extent().x1 / fig.bbox.width + 0.012
            fit(fig, txt(hx, 174, TAG[key], fontsize=11.5, color=T["ink2"]), (x0 + PW - hx) * W * DPI)
            ax = fig.add_axes([x0, fy(E_BOT), PW, fy(E_TOP) - fy(E_BOT)])
            v_draw_frame(ax, frames[i], CROP)
            v_draw_contour(ax, np.asarray(cont[i]) + 0.5, lw=1.1, alpha=0.5)
            v_draw_box(ax, ref[i], V_ON_FRAME["ref"], lw=1.7, ls=(0, (4, 3)), z=7)
            b0, bi = boxes[key][0], boxes[key][i]
            v_draw_box(ax, bi, ONF[key], lw=3.2, z=6)
            _shade(ax, bi, ref[i], ONF[key], CROP)
            # the measured edge: the model's bottom edge now (thick) and at end-diastole (dotted); thin leaders carry both to its arrow
            e1, = ax.plot([bi[0], bi[2]], [bi[3], bi[3]], color=ONF[key], lw=5.6, zorder=8, solid_capstyle="butt")
            e1.set_path_effects(v_halo(7.0))
            e0, = ax.plot([b0[0], b0[2]], [b0[3], b0[3]], color=ONF[key], lw=3.0, ls=(0, (1, 1.5)), zorder=8)
            e0.set_path_effects(v_halo(4.6))
            for yy, ls_ in ((bi[3], "-"), (b0[3], (0, (1, 1.5)))):
                l_, = ax.plot([max(bi[2], b0[2]) if ls_ != "-" else bi[2], X_MODEL + 9], [yy, yy], color=ONF[key], lw=1.3, ls=ls_, zorder=7)
                l_.set_path_effects(v_halo(2.8))
            # a thin leader ties the reference box's bottom edge to its arrow
            l_, = ax.plot([ref[i][2], X_REF + 9], [ref[i][3], ref[i][3]], color="#ffffff", lw=1.0, alpha=0.9, zorder=6)
            l_.set_path_effects(v_halo(2.4))
            travel(ax, X_MODEL, b0[3], bi[3], ONF[key], 4.2, name="model")
            travel(ax, X_REF, ref[0][3], ref[i][3], "#ffffff", 3.0, name="ref.")
            # numbers of this view (test frames, analysis values); dimmed while the clip plays
            al = 1.0 if end else 0.42
            ax.text(0.975, 0.965, clip_share_text(SHR[key]), transform=ax.transAxes, color="#ffffff", fontsize=30, fontweight="heavy",
                    ha="right", va="top", path_effects=v_halo(3.5), alpha=al, zorder=12)
            ax.text(0.975, 0.857, "of the change followed", transform=ax.transAxes, color="#ffffff", fontsize=11.5, ha="right",
                    va="top", path_effects=v_halo(3), alpha=al, zorder=12)
            ax.text(0.975, 0.800, "IoU %.2f" % IOU[key], transform=ax.transAxes, color="#ffffff", fontsize=19, fontweight="bold",
                    ha="right", va="top", path_effects=v_halo(3.2), alpha=al, zorder=12)
            lab = "End-diastole" if i == 0 and not full else ("End-systole" if end else "Systole")
            ax.text(0.03, 0.965, lab, transform=ax.transAxes, color="#ffffff", fontsize=13, fontweight="bold", ha="left", va="top",
                    path_effects=v_halo(3), zorder=12)
            # graph: travel of the bottom edge since end-diastole; its heading sits on the graph, away from the image
            fig.add_artist(plt.Line2D([x0, x0 + PW], [fy(684), fy(684)], color=T["axis"], lw=0.8, transform=fig.transFigure))
            hd = txt(x0, 705, "BOTTOM-EDGE TRAVEL", fontsize=11.5, fontweight="heavy", color=T["ink"])
            fig.canvas.draw()
            j1 = txt(hd.get_window_extent().x1 / fig.bbox.width + 0.010, 705, "frame-to-frame jitter", fontsize=11.5, color=T["ink2"])
            fig.canvas.draw()
            txt(j1.get_window_extent().x1 / fig.bbox.width + 0.007, 705, "%.1f mm" % NOISE[key], fontsize=14, fontweight="heavy", color="#ffffff")
            kt = txt(x0 + PW, 705, "reference", fontsize=11, color=T["ink2"], ha="right")
            fig.canvas.draw()
            kx = kt.get_window_extent().x0 / fig.bbox.width - 0.006
            fig.add_artist(plt.Line2D([kx - 0.026, kx], [fy(705), fy(705)], color=T["ink"], lw=1.6, ls=(0, (4, 3)), transform=fig.transFigure))
            at = fig.add_axes([x0, fy(S_BOT), PW, fy(S_TOP) - fy(S_BOT)])
            at.set_facecolor(T["surface"])
            for s_ in at.spines.values():
                s_.set_visible(False)
            at.set_xlim(-2.2, N + 2.6)
            at.set_ylim(*YL)
            at.set_xticks([])
            at.set_yticks([])
            xs = np.arange(N)
            at.plot([0, N - 1], [0, 0], color=T["axis"], lw=0.9, zorder=1)
            at.plot(xs, CUR["ref"], color=T["ink"], lw=1.7, ls=(0, (4, 3)), zorder=3)
            at.plot([0, N - 1], [CUR["ref"][0], CUR["ref"][-1]], marker="o", ms=8, mfc=T["surface"], mec=T["ink"], mew=1.6, ls="none", zorder=4)
            at.plot(xs[: upto + 1], CUR[key][: upto + 1], color=COL[key], lw=3.4, solid_capstyle="round", solid_joinstyle="round", zorder=6)
            at.plot([upto], [CUR[key][upto]], marker="o", ms=11, mfc=COL[key], mec=T["surface"], mew=2.0, ls="none", zorder=8)
            if end:
                # the gap between the two end points: the difference of the two excursions (test frames, analysis values)
                ya, yb_ = float(CUR[key][-1]), float(CUR["ref"][-1])
                xg = N - 1 + 0.75
                at.plot([xg, xg], [ya, yb_], color="#ffffff", lw=2.2, zorder=7, solid_capstyle="butt")
                for yy in (ya, yb_):
                    at.plot([xg - 0.22, xg + 0.22], [yy, yy], color="#ffffff", lw=2.2, zorder=7, solid_capstyle="butt")
                at.text(xg + 0.38, (ya + yb_) / 2, "%.1f mm" % ERR[key], fontsize=13.5, fontweight="heavy", color="#ffffff", ha="left", va="center", zorder=9)
            # scale bar (a constant of the axis, not a value of the clip), away from the common starting point of the curves
            _r = YL[1] - YL[0]
            yb = YL[0] + 0.06 * _r if (0 - YL[0]) > 0.5 * _r else YL[1] - 0.22 * _r - 5.0
            at.plot([-1.95, -1.95], [yb, yb + 5.0], color=T["ink2"], lw=1.6, zorder=2, solid_capstyle="butt")
            at.text(-1.72, yb + 2.5, "5 mm", fontsize=10.5, color=T["ink2"], ha="left", va="center")
            at.annotate("↑ apex", (-2.1, yb + 5.0), xytext=(0, 6), textcoords="offset points", fontsize=10.5, color=T["ink2"], ha="left",
                        va="bottom")
            # time axis under the graph
            tl = txt(x0, 900, "end-diastole", fontsize=10.5, color=T["ink2"])
            tr = txt(x0 + PW, 900, "end-systole", fontsize=10.5, color=T["ink2"], ha="right")
            fig.canvas.draw()
            xa = tl.get_window_extent().x1 / fig.bbox.width + 0.010
            xb = tr.get_window_extent().x0 / fig.bbox.width - 0.010
            fig.add_artist(FancyArrowPatch((xa, fy(900)), (xb, fy(900)), arrowstyle="->", mutation_scale=11, lw=0.9, color=T["muted"],
                                           transform=fig.transFigure))
        fit(fig, txt(0.03, 926, "Share followed, IoU and the gap at the end of the graph: box-derived, from the end-diastolic and end-systolic test frames, as in the analysis.",
                     fontsize=9.8, color=T["ink2"]), full_w)
        fit(fig, txt(0.03, 944, "Jitter: from the displayed frames, no reference used (SD of the edge around its local trend). Frames between the two test frames are display only; "
                     "their reference is the dataset's sequence outline (provenance undocumented).", fontsize=9.8, color=T["ink2"]), full_w)
        fit(fig, txt(0.03, 962, "Qwen2.5-VL-7B with LoRA; apical four-chamber view; each frame is a separate query. Images: CAMUS (Leclerc et al., IEEE TMI 2019), "
                     "CC BY-NC-SA 4.0; cropped, slowed, boxes and outline overlaid.", fontsize=9.2, color=T["muted"]), full_w)
        fig.canvas.draw()
        im = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        plt.close(fig)
        return im

    return [render(N - 1, full=True)] + [render(i) for i in range(N - 1)]


MAIL_WD, MAIL_HD = 600, 508   # displayed pixels of the e-mail clip (three lines of small print)


def mail_clip_frames(clip, nv, pick_line, scale=1.0):
    """The clip of two recipes laid out for an e-mail body: 600 px wide at scale 1, with the title, fewer text
    lines and larger type than the page clip; the same numbers and checks. Returns [PIL images], end state first."""
    import matplotlib.pyplot as plt
    cur, yl = _clip_geometry(clip, nv)
    family = use_lato()
    with plt.rc_context(_v_rc(family)):
        return _mail_clip(clip, nv, cur, yl, pick_line, scale, plt)


def _mail_clip(clip, nv, CUR, YL, pick_line, S, plt):
    from matplotlib.patches import FancyArrowPatch
    from PIL import Image
    T = V_DARK
    frames, ref, boxes, cont = clip["frames"], clip["ref"], clip["boxes"], clip["contours"]
    N = len(frames)
    COL = {"main": T["main"], "vt": T["vt"]}
    ONF = {"main": V_ON_FRAME["main"], "vt": V_ON_FRAME["vt"]}
    SHR, IOU, NOISE, ERR = nv["share"], nv["iou_es"], nv["jitter"], nv["gap"]
    WD, HD = MAIL_WD, MAIL_HD
    PX0 = {"main": 16, "vt": 304}
    PWD, E_TOP, E_BOT = 280, 108, 328
    S_TOP, S_BOT = 362, 432
    HEAD = {"main": "LoRA on the language model", "vt": "+ LoRA on the vision tower"}
    TAG = {"main": "the main recipe", "vt": "secondary analysis, 2 training runs"}
    K = 0.62  # line widths against the page clip
    allb = np.array(ref + boxes["main"] + boxes["vt"])
    cx, cy = (allb[:, 0].min() + allb[:, 2].max()) / 2, (allb[:, 1].min() + allb[:, 3].max()) / 2
    ch = (allb[:, 3].max() - allb[:, 1].min()) + 40
    cw = ch * PWD / (E_BOT - E_TOP)
    cx += 0.17 * cw
    CROP = (cx - cw / 2, cy - ch / 2, cx + cw / 2, cy + ch / 2)
    DPX = cw / PWD  # data pixels per displayed pixel
    X_MODEL = allb[:, 2].max() + 16 * DPX
    X_REF = X_MODEL + 34 * DPX

    def travel(ax, x, y0, y1, color, lw, name):
        t, = ax.plot([x - 5 * DPX, x + 5 * DPX], [y0, y0], color=color, lw=lw * 0.8, zorder=9, solid_capstyle="butt")
        t.set_path_effects(v_halo(lw + 1.0))
        if abs(y1 - y0) >= 3:
            a = FancyArrowPatch((x, y0), (x, y1), arrowstyle="-|>", mutation_scale=13, lw=lw, color=color, zorder=10, shrinkA=0, shrinkB=0)
            a.set_path_effects(v_halo(lw + 1.2))
            ax.add_patch(a)
        ax.text(x, max(y0, y1) + 5 * DPX, name, color="#ffffff", fontsize=10.5 * 0.72, fontweight="bold", ha="center", va="top", zorder=11, path_effects=v_halo(2.2))

    def render(i, full=False):
        fig = plt.figure(figsize=(WD / 100, HD / 100), dpi=100 * S, facecolor=T["surface"])
        R = fig.canvas.get_renderer()

        def tx(x, y, s, px, color=None, weight="normal", va="top", ha="left"):
            return fig.text(x / WD, 1 - y / HD, s, fontsize=px * 0.72, color=color or T["ink"], fontweight=weight, va=va, ha=ha)

        def wpx(t):
            return t.get_window_extent(R).width / S

        def axes(x, y0, y1, w):
            return fig.add_axes([x / WD, 1 - y1 / HD, w / WD, (y1 - y0) / HD])

        def room(t):
            if wpx(t) > WD - 32:
                raise ValueError(f"mail clip: a text line is {wpx(t):.0f} px wide, more than {WD - 32} px")

        room(tx(16, 12, CLIP_TITLE, 23, weight="heavy"))
        room(tx(16, 45, "Same test view, two fine-tuning recipes. Dashed box: reference. Solid box: model.", 12.5))
        upto = N - 1 if full else i
        end = full or i == N - 1
        for key in ("main", "vt"):
            x0 = PX0[key]
            fig.add_artist(plt.Line2D([x0 / WD, (x0 + 14) / WD], [1 - 78 / HD, 1 - 78 / HD], color=COL[key], lw=3.4, solid_capstyle="round", transform=fig.transFigure))
            tx(x0 + 21, 70, HEAD[key], 13.8, weight="bold")
            tg = tx(x0 + 21, 89, TAG[key], 10.8, color=T["ink2"])
            # the phase of the shown frame, at the right end of the tag line (outside the image)
            lab = "End-diastole" if i == 0 and not full else ("End-systole" if end else "Systole")
            ph = tx(x0 + PWD, 89, lab, 11.5, weight="bold", color="#ffffff", ha="right")
            if ph.get_window_extent(R).x0 - tg.get_window_extent(R).x1 < 4 * S:
                raise ValueError(f"mail clip: the phase label '{lab}' runs into the tag line of the {key} panel")
            ax = axes(x0, E_TOP, E_BOT, PWD)
            v_draw_frame(ax, frames[i], CROP)
            v_draw_contour(ax, np.asarray(cont[i]) + 0.5, lw=0.8, alpha=0.5)
            v_draw_box(ax, ref[i], V_ON_FRAME["ref"], lw=1.2, ls=(0, (4, 3)), z=7)
            b0, bi = boxes[key][0], boxes[key][i]
            v_draw_box(ax, bi, ONF[key], lw=3.2 * K, z=6)
            _shade(ax, bi, ref[i], ONF[key], CROP)
            e1, = ax.plot([bi[0], bi[2]], [bi[3], bi[3]], color=ONF[key], lw=5.6 * K, zorder=8, solid_capstyle="butt")
            e1.set_path_effects(v_halo(7.0 * K))
            e0, = ax.plot([b0[0], b0[2]], [b0[3], b0[3]], color=ONF[key], lw=3.0 * K, ls=(0, (1, 1.5)), zorder=8)
            e0.set_path_effects(v_halo(4.6 * K))
            for yy, ls_ in ((bi[3], "-"), (b0[3], (0, (1, 1.5)))):
                l_, = ax.plot([max(bi[2], b0[2]) if ls_ != "-" else bi[2], X_MODEL + 5 * DPX], [yy, yy], color=ONF[key], lw=1.0, ls=ls_, zorder=7)
                l_.set_path_effects(v_halo(2.0))
            l_, = ax.plot([ref[i][2], X_REF + 5 * DPX], [ref[i][3], ref[i][3]], color="#ffffff", lw=0.8, alpha=0.9, zorder=6)
            l_.set_path_effects(v_halo(1.8))
            travel(ax, X_MODEL, b0[3], bi[3], ONF[key], 4.2 * K, "model")
            travel(ax, X_REF, ref[0][3], ref[i][3], "#ffffff", 3.0 * K, "ref.")
            al = 1.0 if end else 0.42
            ax.text(0.975, 0.965, clip_share_text(SHR[key]), transform=ax.transAxes, color="#ffffff", fontsize=27 * 0.72, fontweight="heavy", ha="right", va="top", path_effects=v_halo(2.6), alpha=al, zorder=12)
            ax.text(0.975, 0.815, "of the change followed", transform=ax.transAxes, color="#ffffff", fontsize=11 * 0.72, ha="right", va="top", path_effects=v_halo(2.2), alpha=al, zorder=12)
            ax.text(0.975, 0.745, "IoU %.2f" % IOU[key], transform=ax.transAxes, color="#ffffff", fontsize=14.5 * 0.72, fontweight="bold", ha="right", va="top", path_effects=v_halo(2.4), alpha=al, zorder=12)
            # graph: travel of the bottom edge since end-diastole
            hd = tx(x0, 340, "BOTTOM-EDGE TRAVEL", 10.8, weight="heavy")
            j1 = tx(x0 + wpx(hd) + 8, 340, "frame-to-frame jitter", 10.8, color=T["ink2"])
            tx(x0 + wpx(hd) + 8 + wpx(j1) + 5, 338.5, "%.1f mm" % NOISE[key], 12.8, weight="heavy", color="#ffffff")
            at = axes(x0, S_TOP, S_BOT, PWD)
            at.set_facecolor(T["surface"])
            for s_ in at.spines.values():
                s_.set_visible(False)
            at.set_xlim(-2.2, N + 4.8)
            at.set_ylim(*YL)
            at.set_xticks([])
            at.set_yticks([])
            xs = np.arange(N)
            at.plot([0, N - 1], [0, 0], color=T["axis"], lw=0.7, zorder=1)
            at.plot(xs, CUR["ref"], color=T["ink"], lw=1.2, ls=(0, (4, 3)), zorder=3)
            at.plot([0, N - 1], [CUR["ref"][0], CUR["ref"][-1]], marker="o", ms=5, mfc=T["surface"], mec=T["ink"], mew=1.1, ls="none", zorder=4)
            at.plot(xs[: upto + 1], CUR[key][: upto + 1], color=COL[key], lw=2.3, solid_capstyle="round", solid_joinstyle="round", zorder=6)
            at.plot([upto], [CUR[key][upto]], marker="o", ms=7, mfc=COL[key], mec=T["surface"], mew=1.3, ls="none", zorder=8)
            if end:
                ya, yb_ = float(CUR[key][-1]), float(CUR["ref"][-1])
                xg = N - 1 + 0.8
                at.plot([xg, xg], [ya, yb_], color="#ffffff", lw=1.5, zorder=7, solid_capstyle="butt")
                for yy in (ya, yb_):
                    at.plot([xg - 0.24, xg + 0.24], [yy, yy], color="#ffffff", lw=1.5, zorder=7, solid_capstyle="butt")
                at.text(xg + 0.45, (ya + yb_) / 2, "%.1f mm" % ERR[key], fontsize=12 * 0.72, fontweight="heavy", color="#ffffff", ha="left", va="center", zorder=9)
            _r = YL[1] - YL[0]
            yb = YL[0] + 0.06 * _r if (0 - YL[0]) > 0.5 * _r else YL[1] - 0.22 * _r - 5.0
            at.plot([-1.9, -1.9], [yb, yb + 5.0], color=T["ink2"], lw=1.2, zorder=2, solid_capstyle="butt")
            at.text(-1.55, yb + 2.5, "5 mm", fontsize=10 * 0.72, color=T["ink2"], ha="left", va="center")
            tl = tx(x0, 436, "end-diastole", 10.3, color=T["ink2"])
            tr = tx(x0 + PWD, 436, "end-systole", 10.3, color=T["ink2"], ha="right")
            fig.add_artist(FancyArrowPatch(((x0 + wpx(tl) + 6) / WD, 1 - 442.5 / HD), ((x0 + PWD - wpx(tr) - 6) / WD, 1 - 442.5 / HD), arrowstyle="->", mutation_scale=8, lw=0.7,
                                           color=T["muted"], transform=fig.transFigure))
        room(tx(16, 458, pick_line, 10.3, color=T["ink2"]))
        room(tx(16, 474, "Qwen2.5-VL-7B with LoRA; each frame is a separate query. Jitter: a post hoc number.", 9.6, color=T["muted"]))
        room(tx(16, 490, "Images: CAMUS (Leclerc et al., IEEE TMI 2019), CC BY-NC-SA 4.0; cropped, slowed, boxes and outline overlaid.", 9.6, color=T["muted"]))
        fig.canvas.draw()
        im = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        plt.close(fig)
        return im

    return [render(N - 1, full=True)] + [render(i) for i in range(N - 1)]


def save_mail_gif(seq, gif_path, colors=128):
    """One global palette of 128 colors (from the end state, the first and the middle frame), no dithering,
    optimized; durations: end state 2.4 s, end-diastole 0.52 s, then 0.19 s per frame. Returns the size."""
    from PIL import Image
    N = len(seq)
    w, h = seq[0].size
    sheet = Image.new("RGB", (w * 3, h))
    for n_, im in enumerate((seq[0], seq[1], seq[N // 2])):
        sheet.paste(im, (n_ * w, 0))
    pal = sheet.quantize(colors=colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    q = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in seq]
    dur = [2400] + [520] + [190] * (N - 2)
    q[0].save(gif_path, save_all=True, append_images=q[1:], duration=dur, loop=0, optimize=True, disposal=1)
    return (w, h)


def save_two_recipe_gif(seq, gif_path):
    """One global palette (from the end state, the first and the middle frame), no dithering;
    durations: end state 2.2 s, end-diastole 0.52 s, then 0.19 s per frame. Returns the size."""
    from PIL import Image
    N = len(seq)
    w, h = seq[0].size
    sheet = Image.new("RGB", (w * 3, h))
    for n_, im in enumerate((seq[0], seq[1], seq[N // 2])):
        sheet.paste(im, (n_ * w, 0))
    pal = sheet.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    q = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in seq]
    dur = [2200] + [520] + [190] * (N - 2)
    q[0].save(gif_path, save_all=True, append_images=q[1:], duration=dur, loop=0, optimize=False, disposal=1)
    return (w, h)


# ---------------------------------------------------------------- inputs of the final visuals
V_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
V_RESULTS = {"test": "results/test/metrics.json", "cv": "results/cv/metrics_cv.json",
             "vt_cv": "posthoc/vt_cv/results/metrics_vt_cv.json",
             "contrasts": "posthoc/contraction_contrasts/results/contrasts.json",
             "baseline": "posthoc/contraction_contrasts/results/average_change_baseline.json",
             "agreement": "posthoc/agreement/results/agreement.json",
             "jitter": "posthoc/clip_jitter/results/clip_jitter.json"}
V_ARM_TEST = {"prior": "prior", "zeroshot": "zeroshot", "main": "vlm_a_ep6", "vt": "vlm_a_vt_ep6",
              "detector": "detector", "unet": "unet"}


def _v_node(x):
    """(est, lo, hi) of a bootstrap summary; a summary withheld by the interpretability rule
    raises (it is never drawn)."""
    if not isinstance(x, dict) or "est" not in x or x.get("interpretable") is False:
        raise ValueError(f"not a drawable summary: {str(x)[:120]}")
    return x["est"], x["ci"][0], x["ci"][1]


def load_figure_numbers(repo=None):
    """Every number drawn in the final visuals, read from the public result files (V_RESULTS)."""
    repo = repo or V_REPO
    ld = lambda k: json.load(open(os.path.join(repo, V_RESULTS[k])))  # noqa: E731
    mt, mc, mv, cc, bl = ld("test"), ld("cv"), ld("vt_cv"), ld("contrasts"), ld("baseline")
    test = {}
    for key, arm in V_ARM_TEST.items():
        test[key] = {"mean_iou": _v_node(mt["localization"][arm]["lv"]["mean_iou"])}
        if key not in ("prior", "zeroshot"):
            test[key]["r_sys_centered"] = _v_node(mt["responsiveness"][arm]["lv"]["centered"])
    cv = {k: _v_node(mc["arms"][a]["lv"]["r_sys_centered"])
          for k, a in (("main", "vlm_ep6"), ("detector", "detector"), ("unet", "unet"))}
    cv["vt"] = _v_node(mv["arms"]["vlm_vt_ep6"]["lv"]["r_sys_centered"])
    mae = {}
    for arm in ("vlm_a_ep6", "vlm_a_vt_ep6", "unet", "detector", "prior"):
        node = mt["contraction"][arm]
        if node.get("interpretable") is False:
            raise ValueError(f"contraction of {arm} is not interpretable")
        mae[arm] = node["bottom_excursion_mm_mae"]
    dd = [c for c in cc["contrasts"] if c["contrast"] == "vlm_a_vt_ep6 - vlm_a_ep6"
          and c["quantity"] == "bottom_excursion_mm_mae" and c["struct"] == "lv"]
    if len(dd) != 1 or not dd[0].get("post_hoc"):
        raise ValueError("the post hoc paired difference is missing")
    rc = lambda node: _v_node(node["lv"]["r_sys_centered"])  # noqa: E731
    contrasts = {   # centered R_sys, LV (named contrasts of the test set and of the two CVs)
        "test": {"unet-main": rc(mt["contrasts"]["unet-vlm_a_ep6"]),
                 "detector-main": rc(mt["contrasts"]["detector-vlm_a_ep6"]),
                 "vt-main": rc(mt["contrasts"]["vlm_a_vt_ep6-vlm_a_ep6"])},
        "cv": {"unet-main": rc(mc["contrasts"]["P1 (main, ep6): unet - vlm_ep6"]),
               "detector-main": rc(mc["contrasts"]["P2 (main, ep6): detector - vlm_ep6"]),
               "vt-main": rc(mv["contrasts"]["vision-tower - main recipe, ep6: vlm_vt_ep6 - vlm_ep6"])}}
    truth_mean = {a: _v_node(mt["contraction"][a]["bottom_excursion_mm_truth_mean"])
                  for a in ("vlm_a_ep6", "vlm_a_vt_ep6", "unet", "detector")}
    warp = {}
    for key in ("main", "vt", "detector", "unet"):
        node = mt["warp"][V_ARM_TEST[key]]["lv"]["110"]
        if node.get("interpretable") is False:
            raise ValueError(f"R_warp of {key} is not interpretable")
        warp[key] = _v_node(node["ratio_uncentered"])
    warp_contrasts = {"unet-main": _v_node(mt["contrasts"]["unet-vlm_a_ep6"]["lv"]["r_warp_110"]),
                      "detector-main": _v_node(mt["contrasts"]["detector-vlm_a_ep6"]["lv"]["r_warp_110"])}
    if not (bl.get("post_hoc") is True and bl.get("quantity") == "bottom_excursion_mm_mae"):
        raise ValueError("the average-change baseline file is not the post hoc bottom-edge result")
    baseline = {"mae": {"est": bl["baseline_mae"]["est"], "ci": bl["baseline_mae"]["ci"]},
                "contrasts": {c["contrast"].split(" - ")[0]: {"est": c["est"], "ci": c["ci"]} for c in bl["contrasts"]}}
    ag = json.load(open(os.path.join(repo, V_RESULTS["agreement"])))
    jt = json.load(open(os.path.join(repo, V_RESULTS["jitter"])))
    if not (ag.get("post_hoc") is True and jt.get("post_hoc") is True):
        raise ValueError("the agreement or jitter result is not marked post hoc")
    ef = {}
    for arm in ("vlm_a_ep6", "vlm_a_vt_ep6", "detector", "unet"):
        node = mt["contraction"][arm]
        ef[arm] = _v_node(node["patient_area_change_spearman_with_EF"])
    ef_ref = mt["contraction"]["vlm_a_ep6"]["truth_patient_area_change_spearman_with_EF"]["est"]
    jitter = {"n_clips": jt["n_clips"], "bottom_mm": {n: v["bottom"]["est"] for n, v in jt["means"].items()}}
    return {"test": test, "cv": cv, "mae": mae, "warp": warp, "warp_contrasts": warp_contrasts, "baseline": baseline,
            "agreement": ag, "jitter": jitter, "ef_spearman": ef, "ef_spearman_reference": ef_ref,
            "contrast_unet_main_r_sys_centered": contrasts["test"]["unet-main"],
            "contrasts_r_sys_centered": contrasts,
            "excursion_truth_mean_mm": truth_mean,
            "zeroshot_lv_queries": {k: mt["localization"]["zeroshot"]["lv"][k] for k in ("n_declined", "n_queries")},
            "posthoc_diff_mae": dd[0], "gif_case": mt["gif_case"],
            "sources": {k: v for k, v in V_RESULTS.items()}}


def load_gif_case(repo=None):
    """The median case recorded by the frozen analysis (results/test/metrics.json gif_case)."""
    return json.load(open(os.path.join(repo or V_REPO, V_RESULTS["test"])))["gif_case"]


def load_n_test_patients(repo=None):
    """The number of test patients analyzed (results/test/metrics.json meta)."""
    return json.load(open(os.path.join(repo or V_REPO, V_RESULTS["test"])))["meta"]["n_patients"]


def ring_view(sel, cases_json=None):
    """The view ringed in the figure: the lowest-ratio view of select_cases. If figures/cases.json
    (written by the clip code) exists, it must record the same selection."""
    if cases_json and os.path.exists(cases_json):
        saved = json.load(open(cases_json))
        if saved != json.loads(json.dumps(sel)):
            raise SystemExit(f"{cases_json} differs from the case selection of this run")
    return sel["lowest"]["pid"], sel["lowest"]["view"]


def _require_unsealed():
    if os.environ.get("FTH_UNSEAL_TEST") != "1":
        raise SystemExit("refusing: the final visuals read the test split; run with FTH_UNSEAL_TEST=1 "
                         "(reading only; no model is run)")


def load_test_analysis(results_dir, root=None, arms=("vlm_a_ep6", "vlm_a_vt_ep6", "detector", "unet"),
                       repo=None):
    """The objects of the frozen test analysis (scripts/analyze.py: Data, Arm) on the test session's
    outputs and the reader's CAMUS copy. The caller must set FTH_UNSEAL_TEST=1 (reading only; no
    model is run). Returns (analysis module, data, {arm: Arm}, Analysis)."""
    import importlib.util
    from .predio import read_predictions
    _require_unsealed()
    need = [os.path.join(results_dir, "derived", "index_test.json"), os.path.join(results_dir, "derived", "warp_truth_test.json"),
            os.path.join(results_dir, "preds")]
    missing = [p for p in need if not os.path.exists(p)]
    if missing:
        raise SystemExit(f"the test session's outputs are missing ({', '.join(missing)}); they are not in the "
                         "repository, so the figures and clips cannot be rerun without them")
    repo = repo or V_REPO
    spec = importlib.util.spec_from_file_location("fth_analysis", os.path.join(repo, "scripts", "analyze.py"))
    AN = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(AN)
    mt = json.load(open(os.path.join(repo, V_RESULTS["test"])))
    data = AN.Data("test", os.path.join(results_dir, "derived", "index_test.json"), root or AN.DEFAULT_ROOT,
                   os.path.join(repo, "results", "prior_train.json"),
                   os.path.join(results_dir, "derived", "warp_truth_test.json"))
    src = mt["meta"]["arm_sources"]
    loaded = {}
    for n in arms:
        preds, info = read_predictions(os.path.join(results_dir, "preds", src[n]))
        loaded[n] = AN.Arm(n, preds, info, source=src[n])
    return AN, data, loaded, AN.Analysis(data, loaded, tuple(mt["meta"]["structs"]))


def gif_candidates(AN, an, arm_name="vlm_a_ep6", s="lv"):
    """The candidate views of the GIF rule of PRESPEC section 6 with their ratios, in testing-list
    order: the loop of scripts/analyze.py gif_case (same objects and functions), returned in full."""
    from . import metrics as M
    from .io import load_half_sequence
    d, arm = an.d, an.arms[arm_name]
    cands = []
    for (ied, ies) in d.pairs:
        fe, fs = d.frames[ied], d.frames[ies]
        if fe["view"] != "4CH" or fe["IQ"] != "Good":
            continue
        if fe["ref"].get(s) is None or fs["ref"].get(s) is None:
            continue
        _, b0 = arm.get(fe["fkey"], s)
        _, b1 = arm.get(fs["fkey"], s)
        dp, _ = M.pred_delta(b0, b1)
        ratio = M.per_view_ratio(dp, M.delta(fe["ref"][s], fs["ref"][s]))
        if not np.isfinite(ratio):
            continue
        if not load_half_sequence(d.root, fe["pid"], "4CH", want_img=False)["lv_area_consistent"]:
            continue
        cands.append((fe["pid"], float(ratio)))
    return cands


def select_cases(AN, an, metrics_gif_case):
    """The median case (the frozen gif_case, which must equal results/test/metrics.json) and the
    eligible view with the lowest VLM-A ratio (the same candidate loop; ties by testing-list order)."""
    from . import metrics as M
    g = AN.gif_case(an, "vlm_a_ep6")
    for k in ("pid", "view", "ratio", "n_candidates"):
        if g.get(k) != metrics_gif_case.get(k):
            raise SystemExit(f"the median case differs from results/test/metrics.json gif_case: {k} "
                             f"{g.get(k)!r} vs {metrics_gif_case.get(k)!r}")
    cands = gif_candidates(AN, an)
    if len(cands) != g["n_candidates"] or cands[M.lower_median_index([c[1] for c in cands])][0] != g["pid"]:
        raise SystemExit("the candidate loop does not reproduce the frozen gif_case")
    order = sorted(range(len(cands)), key=lambda i: (cands[i][1], i))
    low = cands[order[0]]
    return {"rule": "PRESPEC section 6 eligibility (test A4C, ImageQuality Good, half-sequence "
                    "consistent with the .cfg ED/ES indices, nonzero reference change); statistic: "
                    "the VLM-A (vlm_a_ep6) uncentered LV ratio; median = the frozen gif_case (lower "
                    "median); lowest = the smallest ratio, ties by testing-list order",
            "n_eligible": len(cands),
            "median": {"pid": g["pid"], "view": "4CH", "ratio_vlm_a_ep6": g["ratio"],
                       "selected": "by the rule fixed in advance (PRESPEC section 6)"},
            "lowest": {"pid": low[0], "view": "4CH", "ratio_vlm_a_ep6": low[1],
                       "selected": "after the results were known (post hoc display)"}}


def excursion_points(data, arm, s="lv"):
    """Per view (reference, box-derived) bottom-edge excursion in mm: the pair loop of
    scripts/analyze.py Analysis.contraction (pairs with a missing box excluded)."""
    by_view = excursion_by_view(data, arm, s)
    return (np.array([v[0] for v in by_view.values()]), np.array([v[1] for v in by_view.values()]))


def excursion_by_view(data, arm, s="lv"):
    """{(pid, view): (reference mm, box-derived mm)} in pair order: the loop of excursion_points.
    These are the values printed in the clips and ringed in the figure."""
    from . import metrics as M
    out = {}
    for (ied, ies) in data.pairs:
        fe, fs = data.frames[ied], data.frames[ies]
        t0, t1 = fe["ref"].get(s), fs["ref"].get(s)
        if t0 is None or t1 is None:
            continue
        _, b0 = arm.get(fe["fkey"], s)
        _, b1 = arm.get(fs["fkey"], s)
        if b0 is None or b1 is None:
            continue
        sy = data.spacing_y(fe["pid"], fe["view"])
        out[(fe["pid"], fe["view"])] = (M.bottom_excursion_mm(t0, t1, fe["H"], sy), M.bottom_excursion_mm(b0, b1, fe["H"], sy))
    return out


def view_rise(data, arms, pid, view):
    """The bottom-edge excursions of one view from the analysis objects: {'ref', 'main', 'vt'} in mm
    (reference from VLM-A's pair; the two reference values must agree)."""
    m = excursion_by_view(data, arms["vlm_a_ep6"]).get((pid, view))
    v = excursion_by_view(data, arms["vlm_a_vt_ep6"]).get((pid, view))
    if m is None or v is None:
        raise ValueError(f"{pid} {view}: no analysis value of the bottom-edge excursion for both recipes")
    if m[0] != v[0]:
        raise ValueError(f"{pid} {view}: the reference excursion differs between the two pairs")
    return {"ref": m[0], "main": m[1], "vt": v[1]}


def clip_inputs(results_dir, root, pid, view="4CH"):
    """A two-recipe clip: the half-sequence frames in ED->ES order (from the .cfg indices), the
    reference LV box and outline per frame, and the display-only clip boxes of the two recipes
    (status 'box' only), in pixels; the pixel spacing from the half-sequence header. The caller
    must set FTH_UNSEAL_TEST=1 (reading only; no model is run)."""
    _require_unsealed()
    import nibabel as nib
    from .boxes import tight_box
    from .io import load_half_sequence
    seq = load_half_sequence(root, pid, view)
    check_clip(seq)
    order = clip_order(seq["ed_idx"], seq["es_idx"])
    T, H, W = seq["masks"].shape
    out = {"pid": pid, "view": view, "order": order, "frames": [], "ref": [], "contours": [],
           "boxes": {"main": [], "vt": []}}
    for i in order:
        out["frames"].append(seq["frames"][i])
        b = tight_box(seq["masks"][i] == 1)
        out["ref"].append(None if b is None else [float(x) for x in b])
        c = lv_contour(seq["masks"][i])
        out["contours"].append(np.array([[round(float(r), 3), round(float(q), 3)] for r, q in c]))
    for key, f in (("main", "clips_vlm_a_test.jsonl"), ("vt", "clips_vlm_a_vt_test.jsonl")):
        rows = {}
        for ln in open(os.path.join(results_dir, "preds", f)):
            if not ln.strip():
                continue
            r = json.loads(ln)
            if (r.get("pid"), r.get("view"), r.get("struct"), r.get("cond")) == (pid, view, "lv", CLIP_COND):
                rows[int(_CLIP_PHASE.match(r["phase"]).group(1))] = r
        missing = [i for i in order if i not in rows]
        if missing:
            raise SystemExit(f"clip predictions of {key} lack frames {missing} of {pid} {view}")
        for i in order:
            r = rows[i]
            b = r.get("box_norm") if r.get("status") == "box" else None
            out["boxes"][key].append(None if b is None else [b[0] * W, b[1] * H, b[2] * W, b[3] * H])
    base = os.path.join(root, "database_nifti", pid, f"{pid}_{view}_half_sequence.nii.gz")
    z = nib.load(base).header.get_zooms()
    out["mm_x"], out["mm_y"] = float(z[0]), float(z[1])
    return out
