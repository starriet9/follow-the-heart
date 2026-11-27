"""Fill the headline wording fixed in advance in PRESPEC.md section 5 from an analysis metrics.json.

Usage: python -I scripts/fill_wording.py --metrics results/test/metrics.json
           [--cv-metrics results/cv/metrics_cv.json] [--out results/test/wording.md]
Conventions of section 5: a difference is the comparator minus the VLM unless the sentence says
otherwise; numbers have three decimals; a number of an arm that was not run is replaced, together
with its interval, by "not run", and a sentence or clause whose subject arm, or all of whose
comparator arms, were not run by its name and "not run"; a number withheld by the
interpretability rule of section 3 is replaced, together with its interval, by "not
interpretable". A sentence is chosen on the unrounded interval ends, and an end exactly 0 counts
as including 0 (section 3). The P1 and P2 sentences are chosen by the test interval alone; the
cross-validation adds its fixed sentences after the P1 sentence and after the "After P2"
sentence, or "The cross-validation was not completed." once after the "After P2" sentence.
Under outcome D only the D sentence, the Localization and Limits sentences and a pointer to the
localization table are written. Every template is copied verbatim from PRESPEC.md
(tests/test_fill_wording.py checks that each occurs there). Lines marked "(not fixed wording)"
are not templates of section 5.
"""
import argparse
import os
import re

from fth.compat import load_json

ND = 3
NR, NI = "not run", "not interpretable"

# ---------------------------------------------------------------- templates (PRESPEC section 5)
T_HEADLINE = ("On the CAMUS test set (50 patients, apical two- and four-chamber views, "
              "end-diastolic and end-systolic frames), a Qwen2.5-VL-7B tuned with LoRA on its "
              "language model, vision tower frozen (the main recipe; \"the VLM\" below), localizes "
              "the left ventricle "
              "(mean IoU [x]; image-blind box [x]; U-Net [x]). Between "
              "end-diastole and end-systole its boxes follow [uncentered R_sys] of the change and "
              "[centered R_sys] of the patient-specific part of it (U-Net [x] and [x]).")
T_P1 = {"above": "On the patient-specific part the U-Net follows more than the VLM (U-Net minus "
                 "VLM [d], 95% interval [lo, hi]).",
        "includes": "On the patient-specific part the VLM and the U-Net are not separated (U-Net "
                    "minus VLM [d], 95% interval [lo, hi]).",
        "below": "On the patient-specific part the VLM's boxes followed more than the U-Net's "
                 "(U-Net minus VLM [d], 95% interval [lo, hi])."}
T_P2 = {"above": "A detector trained on the same boxes follows [x] of the patient-specific part "
                 "(detector minus VLM [d], 95% interval [lo, hi]): the box labels were sufficient "
                 "for more responsiveness than the VLM reached.",
        "includes": "A detector trained on the same boxes follows [x] of the patient-specific part. "
                    "It is not separated from the VLM (detector minus VLM [d], 95% interval "
                    "[lo, hi]); this test comparison does not show whether the box labels suffice "
                    "for more responsiveness than the VLM reached.",
        "below": "A detector trained on the same boxes follows [x] of the patient-specific part, "
                 "less than the VLM (detector minus VLM [d], 95% interval [lo, hi])."}
T_AFTER_P2 = ("This is one detector recipe, not a controlled ablation of the differences between "
              "the two models; LV mean IoU is [x] for the VLM and [x] for the detector.")
T_LENGTH = ("At [n] epochs the VLM follows [x] of the patient-specific part (mean IoU [x]); on the "
            "patient-specific part, 6 epochs minus 3 epochs is [d] (95% interval [lo, hi]).")
T_LOCALIZATION = ("On LV mean IoU, detector minus VLM is [d] (95% interval [lo, hi]) and U-Net "
                  "minus VLM is [d] (95% interval [lo, hi]).")
T_LOCALIZATION_EXTRA = ("For localization, the box labels were sufficient for more than the VLM "
                        "reached.")
T_SEEDS = ("With the other two detector seeds, detector minus VLM on the patient-specific part is "
           "[d] and [d], and [d] (95% interval [lo, hi]) against the mean of the three seeds; for "
           "the U-Net, [d] and [d], and [d] (95% interval [lo, hi]).")
T_LA = ("For the left atrium, comparator minus VLM on the patient-specific part is [d] (95% "
        "interval [lo, hi]) for the detector and [d] (95% interval [lo, hi]) for the U-Net; on "
        "mean IoU, [d] (95% interval [lo, hi]) and [d] (95% interval [lo, hi]).")
T_LOO = ("Leaving out any one patient, U-Net minus VLM on the patient-specific part ranges from "
         "[min] to [max], and detector minus VLM from [min] to [max].")
T_CONSEQUENCE = ("The box-area change implied by the VLM's boxes is [ratio] (95% interval "
                 "[lo, hi]) of the true box-area change (U-Net [ratio]).")
T_LIMITS = ("The intervals reflect the sampling of patients for these trained models, not "
            "run-to-run training variation. Noise in the reference boxes lowers every slope, so a "
            "value of 1 is not expected even from a perfect model; the U-Net value is given as a "
            "practical reference.")
T_CV = ("In the 5-fold cross-validation over the 400 training patients (each patient predicted by "
        "models trained on the other 320), [U-Net / detector] minus VLM on the patient-specific "
        "part is [d] (95% interval [lo, hi]; patient sampling only, the five fold models taken as "
        "fixed).")
T_CV_READ = {"above": "In this secondary analysis the fold [U-Nets / detectors] followed more than "
                      "the fold VLMs.",
             "includes": "In this secondary analysis the two were not separated.",
             "below": "In this secondary analysis the fold [U-Nets / detectors] followed less than "
                      "the fold VLMs."}
T_CV_NI = ("In the 5-fold cross-validation, [U-Net / detector] minus VLM on the patient-specific "
           "part is not interpretable.")
T_CV_NOT_DONE = "The cross-validation was not completed."
T_SECOND_SEED = ("With a second training seed the VLM follows [x] of the patient-specific part; "
                 "U-Net minus VLM and detector minus VLM are [d] and [d] against the seed-0 "
                 "comparators, and [d] and [d] against the seed-1 comparators.")
T_VT_END_ONE = "; seed 0 of each recipe, and the vision-tower recipe was trained once."
T_VT_END_TWO = "; seed 0 of each recipe."      # if a second vision-tower seed was trained
T_VT = ("With LoRA also on the vision tower the model follows [x] of the patient-specific part "
        "(vision-tower run minus main recipe [d], 95% interval [lo, hi]) and reaches LV mean IoU "
        "[x] (vision-tower run minus main recipe [d], 95% interval [lo, hi])" + T_VT_END_ONE)
T_VT_NOT_SEP = ("On the patient-specific part the vision-tower run and the main recipe are not "
                "separated.")
T_VT_AGAINST = ("U-Net minus vision-tower run is [d] (95% interval [lo, hi]) on the "
                "patient-specific part and [d] (95% interval [lo, hi]) on LV mean IoU; detector "
                "minus vision-tower run is [d] (95% interval [lo, hi]) and [d] (95% interval "
                "[lo, hi]).")
T_VT_UNET_NOT_SEP = ("On the patient-specific part the U-Net and the vision-tower run are not "
                     "separated.")
T_VT2 = ("A second training seed of the vision-tower recipe follows [x] of the patient-specific "
         "part and reaches LV mean IoU [x]. Averaged over the two seeds of each recipe, "
         "vision-tower minus main recipe on the patient-specific part is [d] (95% interval "
         "[lo, hi]); U-Net minus the mean of the two vision-tower seeds is [d] (95% interval "
         "[lo, hi]).")
# the parts after "After P2", in the order of the paragraph of section 5 (the headline, P1, P2
# and After P2 with their cross-validation sentences come first)
ORDER_AFTER_P2 = ("Training length", "Second seed", "Vision tower", "Vision tower, second seed",
                  "Localization", "Comparator seeds", "Left atrium", "One patient left out",
                  "Consequence", "Label source", "Limits")
T_LABEL_SOURCE = ("For LV localization, a VLM trained on 100 expert-labeled and 300 "
                  "detector-labeled patients was within 0.02 mean IoU of the VLM trained on 400 "
                  "expert-labeled patients (400-expert run minus mixed run [d], 95% interval "
                  "[lo, hi]; one run each).")
T_D = {"includes": "On the CAMUS test set this LoRA recipe was not separated from the image-blind "
                   "box for the left ventricle (VLM minus image-blind box [d], 95% interval "
                   "[lo, hi]).",
       "below": "On the CAMUS test set this LoRA recipe scored below the image-blind box for the "
                "left ventricle (VLM minus image-blind box [d], 95% interval [lo, hi])."}

TEMPLATES = ([T_HEADLINE, T_AFTER_P2, T_LENGTH, T_LOCALIZATION, T_LOCALIZATION_EXTRA, T_SEEDS,
              T_LA, T_LOO, T_CONSEQUENCE, T_LIMITS, T_CV, T_CV_NI, T_CV_NOT_DONE, T_SECOND_SEED,
              T_VT, T_VT_END_TWO, T_VT_NOT_SEP, T_VT_AGAINST, T_VT_UNET_NOT_SEP, T_VT2,
              T_LABEL_SOURCE]
             + list(T_P1.values()) + list(T_P2.values()) + list(T_CV_READ.values())
             + list(T_D.values()))

# a quantity and, if present, its interval: one value fills both, or "not run"/"not
# interpretable" replaces both
_UNIT = re.compile(r"\[(d|x|ratio|uncentered R_sys|centered R_sys|n|min|max|U-Nets / detectors"
                   r"|U-Net / detector)\]"
                   r"( \(95% interval \[lo, hi\]\)|, 95% interval \[lo, hi\]"
                   r"| \(95% interval \[lo, hi\];)?")


def num(v):
    """Three decimals; a value that rounds to zero is 0.000 without a sign."""
    t = f"{v:.{ND}f}"
    return f"{0:.{ND}f}" if float(t) == 0 else t


def usable(g):
    """A bootstrap summary that may be quoted (present, finite, not withheld)."""
    return isinstance(g, dict) and g.get("interpretable", True) and g.get("est") is not None


def ivl(g):
    return f"[{num(g['ci'][0])}, {num(g['ci'][1])}]"


def render(value, part):
    """One quantity (and its interval part) of a template."""
    if isinstance(value, str):            # "not run", "not interpretable", a word or a number
        if part and value in (NR, NI) and part.endswith(";"):
            raise ValueError("an interval followed by ';' cannot be replaced")
        return value
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return num(value)
    if not usable(value):
        return NI
    out = num(value["est"])
    if part:
        out += part.replace("[lo, hi]", ivl(value))
    return out


def fill(template, values):
    """Fill the quantities of a template in order; the number of values must match."""
    units = list(_UNIT.finditer(template))
    if len(units) != len(values) or "[lo, hi]" in _UNIT.sub("", template):
        raise ValueError(f"{len(units)} fields, {len(values)} values: {template}")
    it = iter(values)
    return _UNIT.sub(lambda m: render(next(it), m.group(2) or ""), template)


SIDE_TEXT = {"above": "above 0", "includes": "includes 0", "below": "below 0",
             None: "not available"}


def side(g):
    """'above' / 'below' / 'includes' for a usable interval (unrounded ends; an end exactly 0
    includes 0), else None."""
    if not usable(g):
        return None
    lo, hi = g["ci"]
    return "above" if lo > 0 else ("below" if hi < 0 else "includes")


class M:
    def __init__(self, m):
        self.m = m
        self.E = int(m.get("meta", {}).get("main_epochs") or 6)
        self.O = 9 - self.E
        self.a = f"vlm_a_ep{self.E}"

    def has(self, arm):
        return arm in self.m.get("localization", {})

    def contrast(self, x, y, struct="lv", metric="r_sys_centered"):
        """A - B from the contrasts block, NR if an arm was not run."""
        if not (self.has(x) and self.has(y)):
            return NR
        g = self.m.get("contrasts", {}).get(f"{x}-{y}", {}).get(struct, {}).get(metric)
        return g if g is not None else NR

    def named(self, label, struct="lv", metric="r_sys_centered"):
        key = self.m.get("named_contrasts", {}).get(label)
        g = self.m.get("contrasts", {}).get(key, {}).get(struct, {}).get(metric) if key else None
        return g if g is not None else NR

    def iou(self, arm, struct="lv"):
        if not self.has(arm):
            return NR
        return self.m["localization"][arm].get(struct, {}).get("mean_iou") or NR

    def r(self, arm, centered=True, struct="lv"):
        if not self.has(arm):
            return NR
        node = self.m.get("responsiveness", {}).get(arm, {}).get(struct)
        if not node:
            return NR
        if node.get("interpretable") is False:
            return NI
        return node.get("centered" if centered else "uncentered") or NR


def withheld(v):
    """A number withheld by the interpretability rule (not: not run, absent)."""
    return v == NI or (isinstance(v, dict) and v.get("interpretable") is False)


def cv_lines(which, cv, E):
    """The cross-validation sentences after the P1 or P2 sentence (folds complete). Only an
    explicit withheld marker gives the not-interpretable sentence; a missing contrast is an
    error."""
    key = (f"P1 (main, ep{E}): unet - vlm_ep{E}" if which == "P1"
           else f"P2 (main, ep{E}): detector - vlm_ep{E}")
    g = cv.get("contrasts", {}).get(key, {}).get("lv", {}).get("r_sys_centered")
    model = "U-Net" if which == "P1" else "detector"
    if g is None:
        raise ValueError(f"cross-validation complete but {key!r} (lv, r_sys_centered) is absent "
                         "from the cross-validation metrics")
    if withheld(g):
        return [fill(T_CV_NI, [model])]
    if not usable(g):
        raise ValueError(f"cross-validated {key!r} has no estimate")
    s = side(g)
    read = T_CV_READ[s] if s == "includes" else fill(T_CV_READ[s], [model + "s"])
    return [fill(T_CV, [model, g]), read]


def cv_complete(cv):
    return cv is not None and not cv.get("meta", {}).get("missing_rows_allowed") \
        and bool(cv.get("contrasts"))


def build(m, cv=None, source=""):
    W = M(m)
    E, O, a = W.E, W.O, W.a
    split = m.get("meta", {}).get("split", "?")
    out = [f"# Headline wording (PRESPEC section 5), filled from `{source}`", ""]
    if split != "test":
        out += [f"**{'validation' if split == 'val' else split} split, not the test result.** "
                "(The sentence templates are for the test set.)", ""]
    out += [f"Main training length: {E} epochs (VLM-A = `{a}`). Each part names the rule that "
            "selected it.", ""]
    pl = m.get("precondition_L") or {}
    plg = pl.get("lv_mean_iou_minus_prior")
    holds = pl.get("holds")
    loc = fill(T_LOCALIZATION, [W.contrast("detector", a, metric="mean_iou"),
                                W.contrast("unet", a, metric="mean_iou")])
    det_iou = W.contrast("detector", a, metric="mean_iou")
    loc_extra = side(det_iou) == "above"
    loc_line = ("**Localization** (always" + ("; the detector's interval is above 0, so the extra "
                "sentence follows" if loc_extra else "") + "). " + loc
                + (" " + T_LOCALIZATION_EXTRA if loc_extra else ""))
    out += [f"Precondition L (LV mean IoU, VLM-A minus prior): "
            f"{fill('[d] (95% interval [lo, hi])', [plg]) if usable(plg) else NR} -> "
            + {True: "holds", False: "does not hold", None: "not evaluable"}[holds] + ".", ""]
    if holds is False:
        sd = side(plg)
        out += ["## Outcome D (L does not hold)", "",
                f"**Outcome D** (interval of L {SIDE_TEXT[sd]}). " + fill(T_D[sd], [plg]), "",
                loc_line, "", "**Limits.** " + T_LIMITS, "",
                "Then (not fixed wording): the localization table for every arm with miss counts "
                "by type (localization.csv), and responsiveness only where the rule of section 3 "
                "allows (responsiveness.csv).", ""]
        return "\n".join(out) + "\n"
    if holds is None:
        out += ["Precondition L is not evaluable: the parts below are not filled.", ""]
        return "\n".join(out) + "\n"
    complete = cv_complete(cv)
    p1, p2 = W.contrast("unet", a), W.contrast("detector", a)
    out += ["## If L holds", "",
            "**Headline.** " + fill(T_HEADLINE, [
                W.iou(a), W.iou("prior"), W.iou("unet"), W.r(a, False), W.r(a),
                W.r("unet", False), W.r("unet")])
            + (" (sentence template is for the test set)" if split != "test" else ""), ""]
    s1 = side(p1)
    out.append(f"**P1** (interval {SIDE_TEXT[s1]}). " + fill(T_P1[s1], [p1]) if s1
               else f"P1: {render(p1, '')}.")
    if complete:
        out.append("**Cross-validation, P1.** " + " ".join(cv_lines("P1", cv, E)))
    out.append("")
    s2 = side(p2)
    out.append(f"**P2** (interval {SIDE_TEXT[s2]}). " + fill(T_P2[s2], [W.r("detector"), p2])
               if s2 else f"P2: {render(p2, '')}.")
    out.append("**After P2** (always). " + fill(T_AFTER_P2, [W.iou(a), W.iou("detector")]))
    if complete:
        out.append("**Cross-validation, P2.** " + " ".join(cv_lines("P2", cv, E)))
    else:
        out.append("**Cross-validation** (the five folds are not all complete). " + T_CV_NOT_DONE)
    out.append("")
    parts = {}                           # each part's lines, emitted in the order of section 5
    L = W.contrast("vlm_a_ep6", "vlm_a_ep3")
    parts["Training length"] = ("Training length: not interpretable." if withheld(L) else
                                "**Training length** (always). " + fill(T_LENGTH, [
                                    O, W.r(f"vlm_a_ep{O}"), W.iou(f"vlm_a_ep{O}"), L]))
    s1a = f"vlm_a_seed1_ep{E}"
    if W.has(s1a):
        diffs = [W.contrast("unet", s1a), W.contrast("detector", s1a),
                 W.contrast("unet_seed1", s1a), W.contrast("detector_seed1", s1a)]
        parts["Second seed"] = ("Second seed: not interpretable." if all(withheld(v) for v in diffs)
                                else "**Second seed** (run). "
                                + fill(T_SECOND_SEED, [W.r(s1a)] + diffs))
    else:
        parts["Second seed"] = "Second seed: not run."
    vt, vt1 = f"vlm_a_vt_ep{E}", f"vlm_a_vt_seed1_ep{E}"
    if W.has(vt):
        g = W.contrast(vt, a)
        sv = side(g)
        t1 = T_VT if not W.has(vt1) else T_VT[:-len(T_VT_END_ONE)] + T_VT_END_TWO
        uv = W.contrast("unet", vt)
        # mean-IoU numbers are never withheld, so only number-level substitution can apply
        against = [uv, W.contrast("unet", vt, metric="mean_iou"),
                   W.contrast("detector", vt), W.contrast("detector", vt, metric="mean_iou")]
        parts["Vision tower"] = (
            f"**Vision tower** (run; first interval {SIDE_TEXT[sv]}"
            + (f"; U-Net minus vision-tower run {SIDE_TEXT[side(uv)]}" if W.has("unet") else "")
            + "). "
            + fill(t1, [W.r(vt), g, W.iou(vt), W.contrast(vt, a, metric="mean_iou")])
            + (" " + T_VT_NOT_SEP if sv == "includes" else "")
            + (" Vision tower comparators: not run." if not (W.has("unet") or W.has("detector"))
               else " " + fill(T_VT_AGAINST, against)
               + (" " + T_VT_UNET_NOT_SEP if side(uv) == "includes" else "")))
    else:
        parts["Vision tower"] = "Vision tower: not run."
    if W.has(vt1):
        two = W.named("vision-tower seeds mean - VLM-A seeds mean (main)") \
            if all(W.has(x) for x in (vt, vt1, a, s1a)) else NR
        um = W.named("U-Net - vision-tower seeds mean (main)") \
            if all(W.has(x) for x in (vt, vt1, "unet")) else NR
        parts["Vision tower, second seed"] = (
            "Vision tower, second seed: not interpretable." if withheld(two) and withheld(um) else
            "**Vision tower, second seed** (trained). "
            + fill(T_VT2, [W.r(vt1), W.iou(vt1), two, um]))
    else:
        parts["Vision tower, second seed"] = "Vision tower, second seed: not run."
    parts["Localization"] = loc_line
    seeds = ("detector_seed1", "detector_seed2", "unet_seed1", "unet_seed2")
    if not any(W.has(x) for x in seeds):
        parts["Comparator seeds"] = "Comparator seeds: not run."
    else:
        def mean3(three, label):
            return W.named(label) if all(W.has(x) for x in three) else NR
        md = mean3(("detector", "detector_seed1", "detector_seed2"),
                   "P2, mean of the three detector seeds - VLM-A (main)")
        mu = mean3(("unet", "unet_seed1", "unet_seed2"),
                   "P1, mean of the three U-Net seeds - VLM-A (main)")
        vals = [W.contrast("detector_seed1", a), W.contrast("detector_seed2", a), md,
                W.contrast("unet_seed1", a), W.contrast("unet_seed2", a), mu]
        parts["Comparator seeds"] = ("Comparator seeds: not interpretable."
                                     if all(withheld(v) for v in vals) else
                                     "**Comparator seeds** (always). " + fill(T_SEEDS, vals))
    vals = [W.contrast("detector", a, "la"), W.contrast("unet", a, "la"),
            W.contrast("detector", a, "la", "mean_iou"), W.contrast("unet", a, "la", "mean_iou")]
    parts["Left atrium"] = ("Left atrium: not interpretable." if all(withheld(v) for v in vals)
                            else "**Left atrium** (always). " + fill(T_LA, vals))
    loo = m.get("leave_one_patient_out", {})

    def mm(label):
        g = loo.get(label)
        if g is None:
            return [NR, NR]
        if not g.get("interpretable", True):
            return [NI, NI]
        return [g["min"], g["max"]]
    vals = mm("P1: U-Net - VLM-A (main)") + mm("P2: detector - VLM-A (main)")
    parts["One patient left out"] = ("One patient left out: not interpretable."
                                     if all(withheld(v) for v in vals) else
                                     "**One patient left out** (always). " + fill(T_LOO, vals))

    def ratio(arm):
        if not W.has(arm):
            return NR
        con = m.get("contraction", {}).get(arm, {})
        if con.get("interpretable") is False:
            return NI
        return con.get("area_change_ratio_of_means") or NR
    ru, ra = ratio("unet"), ratio(a)
    parts["Consequence"] = ("Consequence: not interpretable." if withheld(ra) else
                            "**Consequence** (always). " + fill(T_CONSEQUENCE, [
                                ra, ru["est"] if usable(ru) else ru]))
    b, c = f"vlm_b_ep{E}", f"vlm_c_ep{E}"
    if W.has(b) and W.has(c):
        cb = W.contrast(c, b, metric="mean_iou")
        ac = W.contrast(a, c, metric="mean_iou")
        ok = (side(cb) == "above" and usable(ac) and ac["ci"][0] >= -0.02
              and ac["ci"][1] <= 0.02)
        txt = fill(T_LABEL_SOURCE, [ac]) if ok else (
            "Reported as measured (not fixed wording): VLM-C minus VLM-B on LV mean IoU "
            + render(cb, " (95% interval [lo, hi])") + "; VLM-A minus VLM-C "
            + render(ac, " (95% interval [lo, hi])") + ".")
        parts["Label source"] = f"**Label source** (run; rule {'met' if ok else 'not met'}). {txt}"
    else:
        parts["Label source"] = "Label source: not run."
    parts["Limits"] = "**Limits** (always). " + T_LIMITS
    for name in ORDER_AFTER_P2:
        out += [parts[name], ""]
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--metrics", required=True)
    ap.add_argument("--cv-metrics", default=None)
    ap.add_argument("--out", default=None, help="default: wording.md next to --metrics")
    a = ap.parse_args()
    m = load_json(a.metrics)
    cv = load_json(a.cv_metrics) if a.cv_metrics and os.path.isfile(a.cv_metrics) else None
    out = a.out or os.path.join(os.path.dirname(a.metrics), "wording.md")
    # the source as <folder>/metrics.json (never an absolute path in the output)
    src = os.path.join(os.path.basename(os.path.dirname(os.path.abspath(a.metrics))),
                       os.path.basename(a.metrics))
    txt = build(m, cv, source=src)
    with open(out, "w") as f:
        f.write(txt)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
