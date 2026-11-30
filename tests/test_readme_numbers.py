"""The numbers typed into README.md and index.html, tied to the result files. Each entry below is a text pattern with
placeholders and the stored values that fill them; the filled text must occur in the document. A changed stored value
or a changed typed digit makes the entry fail. Only result files are read (results/test, results/cv, posthoc/*/results,
figures/cases.json); nothing here opens the test split.

Not covered, because no result file stores them: the IoU of the end-systolic test frame and the end-of-graph distances
of the median clip (they come from the analysis path when the clip is drawn and are checked there)."""
import csv
import html
import json
import os
import re

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _j(rel):
    return json.load(open(os.path.join(REPO, rel)))


MT = _j("results/test/metrics.json")
CV = _j("results/cv/metrics_cv.json")
VT = _j("posthoc/vt_cv/results/metrics_vt_cv.json")
CC = _j("posthoc/contraction_contrasts/results/contrasts.json")
BL = _j("posthoc/contraction_contrasts/results/average_change_baseline.json")
AG = _j("posthoc/agreement/results/agreement.json")
JT = _j("posthoc/clip_jitter/results/clip_jitter.json")
CASES = _j("figures/cases.json")
JROWS = list(csv.DictReader(open(os.path.join(REPO, "posthoc/clip_jitter/results/clip_jitter_per_clip.csv"))))


def _plain(text):
    """Document text with markup removed and whitespace collapsed (the same for Markdown and HTML)."""
    t = re.sub(r"<[^>]+>", "", text)
    t = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", t)
    t = html.unescape(t).replace("`", "").replace("*", "")
    return re.sub(r"\s+", " ", t)


README = _plain(open(os.path.join(REPO, "README.md"), encoding="utf-8").read())
PAGE = _plain(open(os.path.join(REPO, "index.html"), encoding="utf-8").read())
RAW_README = open(os.path.join(REPO, "README.md"), encoding="utf-8").read()

# ------------------------------------------------------------------ number formats as typed
f3 = "{:.3f}".format
f2 = "{:.2f}".format
f1 = "{:.1f}".format


def u1(v):            # one decimal with a typographic minus
    return f1(v).replace("-", "−")


def s1(v):            # signed, one decimal, typographic minus
    return "{:+.1f}".format(v).replace("-", "−")


def ci3(n):
    return f"{f3(n['ci'][0])}, {f3(n['ci'][1])}"


def pct(v):
    return ("−" if round(100 * v) < 0 else "") + "%d%%" % abs(round(100 * v))


# ------------------------------------------------------------------ the stored values
loc = lambda a: MT["localization"][a]["lv"]["mean_iou"]                     # noqa: E731
cen = lambda a: MT["responsiveness"][a]["lv"]["centered"]                    # noqa: E731
unc = lambda a: MT["responsiveness"][a]["lv"]["uncentered"]                  # noqa: E731
warp = lambda a: MT["warp"][a]["lv"]["110"]["ratio_uncentered"]              # noqa: E731
mae = lambda a: MT["contraction"][a]["bottom_excursion_mm_mae"]              # noqa: E731
ef = lambda a: MT["contraction"][a]["patient_area_change_spearman_with_EF"]  # noqa: E731
cvarm = lambda a: (VT if a == "vlm_vt_ep6" else CV)["arms"][a]["lv"]["r_sys_centered"]  # noqa: E731
A = AG["arms"]
B = AG["average_rise_baseline"]
VC = AG["view_counts"]
JM = {k: v["bottom"]["est"] for k, v in JT["means"].items()}
JC = next(c for c in JT["contrasts"] if c["contrast"] == "vlm_a_vt_ep6 - vlm_a_ep6" and c["quantity"] == "bottom")
EFD = next(c for c in CC["contrasts"] if c["contrast"] == "vlm_a_vt_ep6 - vlm_a_ep6" and c["quantity"] == "patient_area_change_spearman_with_EF")
MED = CASES["median"]
MEDJ = {r["model"]: float(r["bottom_edge_mm"]) for r in JROWS if (r["patient"], r["view"]) == (MED["pid"], MED["view"])}
NC = {r["contrast"]: r for r in csv.DictReader(open(os.path.join(REPO, "results/test/named_contrasts.csv")))
      if r["struct"] == "lv" and r["metric"] == "r_sys_centered"}


def nc(name):
    """A named contrast as typed: estimate and interval to three decimals, from named_contrasts.csv (which must agree
    with metrics.json at that precision)."""
    r = NC[name]
    m = MT["contrasts"][name]["lv"]["r_sys_centered"]
    vals = [float(r["est"]), float(r["lo"]), float(r["hi"])]
    assert [f3(v) for v in vals] == [f3(m["est"]), f3(m["ci"][0]), f3(m["ci"][1])], name
    return f"{f3(vals[0])} (95% interval [{f3(vals[1])}, {f3(vals[2])}])"


ROW = {"vlm_a_ep6": "VLM, main recipe (LoRA on the language model)", "vlm_a_vt_ep6": "VLM, LoRA also on the vision tower",
       "detector": "Detector trained on the same boxes", "unet": "U-Net trained on masks"}
CVK = {"vlm_a_ep6": "vlm_ep6", "vlm_a_vt_ep6": "vlm_vt_ep6", "detector": "detector", "unet": "unet"}

IN_SHORT = (f"localizes the left ventricle (mean IoU {f3(loc('vlm_a_ep6')['est'])}; an image-blind fixed box {f3(loc('prior')['est'])}; "
            f"U-Net {f3(loc('unet')['est'])}), and its boxes follow {f3(unc('vlm_a_ep6')['est'])} of the change from end-diastole to "
            f"end-systole and {f3(cen('vlm_a_ep6')['est'])} of the part of that change that is specific to the patient. On that part it is "
            f"not separated on the test set from a U-Net ({f3(cen('unet')['est'])}) or from a detector trained on the same boxes "
            f"({f3(cen('detector')['est'])})")
IN_SHORT_VT = (f"follows {f3(cen('vlm_a_vt_ep6')['est'])} of the patient-specific part, not separated from the main recipe on the test set, "
               f"and reaches mean IoU {f3(loc('vlm_a_vt_ep6')['est'])} (vision-tower run minus main recipe "
               f"{f3(MT['contrasts']['vlm_a_vt_ep6-vlm_a_ep6']['lv']['mean_iou']['est'])})")

ENTRIES = [
    # (name, documents, filled text)
    ("In short: localization and share followed", ("README", "PAGE"), IN_SHORT),
    ("In short: vision-tower run", ("README", "PAGE"), IN_SHORT_VT),
    ("agreement: biases and limits",
     ("README",),
     f"are {s1(A['vlm_a_ep6']['bias_mm'])} mm and {u1(A['vlm_a_ep6']['limits_mm'][0])} to {s1(A['vlm_a_ep6']['limits_mm'][1])} mm for the main recipe, "
     f"{s1(A['vlm_a_vt_ep6']['bias_mm'])} mm and {u1(A['vlm_a_vt_ep6']['limits_mm'][0])} to {s1(A['vlm_a_vt_ep6']['limits_mm'][1])} mm for the vision-tower run, "
     f"{s1(A['detector']['bias_mm'])} mm and {u1(A['detector']['limits_mm'][0])} to {s1(A['detector']['limits_mm'][1])} mm for the detector, "
     f"{s1(A['unet']['bias_mm'])} mm and {u1(A['unet']['limits_mm'][0])} to {s1(A['unet']['limits_mm'][1])} mm for the U-Net, and "
     f"{s1(B['bias_mm'])} mm and {u1(B['limits_mm'][0])} to {s1(B['limits_mm'][1])} mm for the average-rise baseline; the reference rise is "
     f"{f1(MT['contraction']['vlm_a_ep6']['bottom_excursion_mm_truth_mean']['est'])} mm on average"),
    ("agreement: half-widths", ("README",),
     "(" + ", ".join("±" + f1(A[a]["half_width_mm"]) for a in ("vlm_a_ep6", "vlm_a_vt_ep6", "detector", "unet"))
     + f" and ±{f1(B['half_width_mm'])} mm)"),
    ("view counts", ("README",),
     f"larger than the vision-tower run's in {VC['vlm_a_ep6_vs_vlm_a_vt_ep6']['main_larger']} of the {VC['n_views']} test views, smaller in "
     f"{VC['vlm_a_ep6_vs_vlm_a_vt_ep6']['main_smaller']} and equal in {VC['vlm_a_ep6_vs_vlm_a_vt_ep6']['equal']}; it exceeds 5 mm in "
     f"{VC['views_abs_difference_above_threshold']['vlm_a_ep6']} views (vision-tower run {VC['views_abs_difference_above_threshold']['vlm_a_vt_ep6']}, "
     f"detector {VC['views_abs_difference_above_threshold']['detector']}, U-Net {VC['views_abs_difference_above_threshold']['unet']})"),
    ("EF bullet", ("README",),
     f"is {f3(ef('vlm_a_ep6')['est'])} (95% interval [{ci3(ef('vlm_a_ep6'))}]) for the main recipe, {f3(ef('vlm_a_vt_ep6')['est'])} "
     f"([{ci3(ef('vlm_a_vt_ep6'))}]) for the vision-tower run, {f3(ef('detector')['est'])} ([{ci3(ef('detector'))}]) for the detector and "
     f"{f3(ef('unet')['est'])} ([{ci3(ef('unet'))}]) for the U-Net; for the reference boxes it is "
     f"{f3(MT['contraction']['vlm_a_ep6']['truth_patient_area_change_spearman_with_EF']['est'])} "
     f"([{ci3(MT['contraction']['vlm_a_ep6']['truth_patient_area_change_spearman_with_EF'])}])"),
    ("EF post hoc contrast", ("README",), f"vision-tower run minus main recipe {f3(EFD['est'])} (95% interval [{ci3(EFD)}])"),
    ("jitter means and contrast", ("README",),
     f"is {f2(JM['vlm_a_ep6'])} mm for the main recipe, {f2(JM['vlm_a_vt_ep6'])} mm for the vision-tower run, {f2(JM['detector'])} mm for the "
     f"detector and {f2(JM['unet'])} mm for the U-Net, and {f2(JM['reference'])} mm for the dataset's reference boxes"),
    ("jitter contrast", ("README",),
     f"main recipe minus vision-tower run {f2(-JC['est'])} mm (95% interval [{f2(-JC['ci'][1])}, {f2(-JC['ci'][0])}]), larger in "
     f"{JC['n_clips_second_above_first']} of the {JC['n_clips']} clips"),
    ("named secondary: U-Net minus detector", ("README",), f"On the patient-specific part, U-Net minus detector is {nc('unet-detector')}, not separated."),
    ("named secondary: the other training length", ("README",),
     f"At the other training length (3 epochs), U-Net minus VLM is {nc('unet-vlm_a_ep3')} and detector minus VLM is {nc('detector-vlm_a_ep3')}"),
    ("In short: the post hoc measurement sentence", ("README", "PAGE"),
     f"After the test results were known (post hoc): the error of a box-derived, MAPSE-like measurement is "
     f"{f2(mae('vlm_a_ep6')['est'])} mm for the main recipe, larger than the {f2(BL['baseline_mae']['est'])} mm of giving every "
     f"patient the training-average value, and {f2(mae('vlm_a_vt_ep6')['est'])} mm for the vision-tower run, not separated from "
     f"that baseline."),
    ("top caption: the median case's share (main recipe, figures/cases.json)", ("README", "PAGE"),
     f"the median case, chosen by the pre-specified rule, where both recipes follow {pct(MED['ratio_vlm_a_ep6'])} of the change, is"),
    ("median clip: share and jitter", ("README", "PAGE"),
     f"In this view both recipes follow {pct(MED['ratio_vlm_a_ep6'])} of the change."),
    ("median clip: jitter", ("README", "PAGE"),
     f"the jitter of the bottom edge (a post hoc number) is {f1(MEDJ['vlm_a_ep6'])} mm and {f1(MEDJ['vlm_a_vt_ep6'])} mm"),
    ("median clip: views where the main recipe is closer", ("README", "PAGE"),
     f"as it is in {VC['vlm_a_ep6_vs_vlm_a_vt_ep6']['main_smaller']} of the {VC['n_views']} test views"),
    ("worst case among the eligible views", ("README", "PAGE"), f"worst case of the main recipe among {CASES['n_eligible']} test views"),
]

TABLE1 = [f"| {ROW[a]} | {f3(loc(a)['est'])} | {f3(cen(a)['est'])} [{ci3(cen(a))}] | {f3(cvarm(CVK[a])['est'])} [{ci3(cvarm(CVK[a]))}]"
          f"{' †' if a == 'vlm_a_vt_ep6' else ''} | {f3(warp(a)['est'])} [{ci3(warp(a))}] | {f3(mae(a)['est'])} [{ci3(mae(a))}] |"
          for a in ROW]
TABLE1 += [f"| Image-blind box (one fixed box per view) | {f3(loc('prior')['est'])} | 0 by construction | 0 by construction | 0 by construction | "
           f"{f3(mae('prior')['est'])} [{ci3(mae('prior'))}] |",
           f"| The same rise for every patient (training average) † | | | | | {f3(BL['baseline_mae']['est'])} [{ci3(BL['baseline_mae'])}] |",
           f"| The same VLM, not fine-tuned | {f3(loc('zeroshot')['est'])} | not interpretable | not run | not run | not interpretable |"]
TABLE2 = [f"| {ROW[a]} | {s1(A[a]['bias_mm'])}; {u1(A[a]['limits_mm'][0])} to {s1(A[a]['limits_mm'][1])} | {f3(ef(a)['est'])} [{ci3(ef(a))}] | {f2(JM[a])} |"
          for a in ROW]
TABLE2 += [f"| Image-blind box (one fixed box per view) | {s1(AG['image_blind_box']['bias_mm'])}; the box does not move | no change, so no correlation | 0 by construction |",
           f"| The same rise for every patient (training average) † | {s1(B['bias_mm'])}; {u1(B['limits_mm'][0])} to {s1(B['limits_mm'][1])} | | |",
           f"| Reference boxes | | {f3(MT['contraction']['vlm_a_ep6']['truth_patient_area_change_spearman_with_EF']['est'])} "
           f"[{ci3(MT['contraction']['vlm_a_ep6']['truth_patient_area_change_spearman_with_EF'])}] | {f2(JM['reference'])} |"]


@pytest.mark.parametrize("name,docs,text", ENTRIES, ids=[e[0] for e in ENTRIES])
def test_typed_numbers_equal_the_result_files(name, docs, text):
    for d in docs:
        assert text in {"README": README, "PAGE": PAGE}[d], f"{name}: not found in {d}: {text}"


@pytest.mark.parametrize("row", TABLE1 + TABLE2)
def test_table_rows_equal_the_result_files(row):
    assert row in RAW_README.splitlines(), row


def test_the_entries_fail_when_a_typed_digit_changes():
    """A digit changed in the document makes its entry fail (the check is not vacuous)."""
    text = ENTRIES[0][2]
    changed = README.replace(text, text.replace(f3(loc("vlm_a_ep6")["est"]), "0.790", 1))
    assert text not in changed
    row = TABLE1[0]
    assert row.replace(f3(mae("vlm_a_ep6")["est"]), "3.987") not in RAW_README.splitlines()


def test_named_secondary_directions_follow_the_intervals():
    """'not separated' where the interval includes 0, 'followed more' where it lies above 0."""
    inc = lambda n: float(NC[n]["lo"]) <= 0 <= float(NC[n]["hi"])  # noqa: E731
    assert inc("unet-detector") and "U-Net minus detector is " + nc("unet-detector") + ", not separated" in README
    assert float(NC["unet-vlm_a_ep3"]["lo"]) > 0 and inc("detector-vlm_a_ep3")
    assert "at that length the U-Net followed more than the VLM, and the detector and the VLM are not separated" in README



def test_the_post_hoc_measurement_sentence_follows_the_baseline_contrasts():
    """'larger than' where main recipe minus baseline lies above 0; 'not separated' where the vision-tower run minus
    baseline includes 0 (posthoc/contraction_contrasts/results/average_change_baseline.json)."""
    c = {x["contrast"].split(" - ")[0]: x for x in BL["contrasts"]}
    assert c["vlm_a_ep6"]["ci"][0] > 0
    assert c["vlm_a_vt_ep6"]["ci"][0] <= 0 <= c["vlm_a_vt_ep6"]["ci"][1]
    for doc in (README, PAGE):
        assert "mm for the main recipe, larger than the" in doc and "mm for the vision-tower run, not separated from that baseline." in doc
