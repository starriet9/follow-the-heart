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
