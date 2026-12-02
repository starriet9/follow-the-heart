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


# the wall-segment table: arm, group, metric, n, value, lo, hi, minus_prior, lo, hi (two pairs of interval columns)
WROWS = list(csv.reader(open(os.path.join(REPO, "results/test/walls.csv"))))[1:]
WN = 400


def wall(arm, metric):
    """Value, interval, difference from the image-blind box and its interval, for both wall segments pooled."""
    r = [x for x in WROWS if x[0] == arm and x[1] == "walls_pooled" and x[2] == metric]
    assert len(r) == 1 and int(r[0][3]) == WN, (arm, metric)
    return [float(v) if v else None for v in r[0][4:10]]


def wcount(arm):
    """Number of boxes whose center lies on the myocardial mask (the stored share is a count over the 400 boxes)."""
    v = wall(arm, "center_in_myo_mask")[0] * WN
    assert abs(v - round(v)) < 1e-6, (arm, v)
    return int(round(v))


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

VTD = MT["contrasts"]["vlm_a_vt_ep6-vlm_a_ep6"]["lv"]["mean_iou"]
VTCV = VT["contrasts"]["vision-tower - main recipe, ep6: vlm_vt_ep6 - vlm_ep6"]["lv"]["r_sys_centered"]
BLC = {x["contrast"].split(" - ")[0]: x for x in BL["contrasts"]}
assert f3(loc("detector")["est"]) == f3(loc("unet")["est"])      # one number is typed for both in the summary

# the four findings of the summary ("In short"), as typed in the README and, each under its own line, on the page
S1 = (f"Fine-tuning works: the VLM finds the left ventricle. Mean IoU {f3(loc('vlm_a_ep6')['est'])} on 50 held-out patients (LoRA on the language "
      f"model, vision tower frozen: the main recipe), up from {f3(loc('zeroshot')['est'])} before fine-tuning (a fixed box that ignores the image scores "
      f"{f3(loc('prior')['est'])}). A detector trained on the same boxes and a U-Net are more accurate ({f3(loc('unet')['est'])}).")
S2 = (f"Its box follows each patient's own change about two thirds of the way. The box follows {f3(unc('vlm_a_ep6')['est'])} of the whole change "
      f"from end-diastole to end-systole and {f3(cen('vlm_a_ep6')['est'])} (95% interval [{ci3(cen('vlm_a_ep6'))}]) of the part that is specific to "
      f"the patient (the primary measure); on that part it is not separated from the detector ({f3(cen('detector')['est'])}) or the U-Net "
      f"({f3(cen('unet')['est'])}). In the cross-validation over the {CV['meta']['n_patients']} training patients and under a controlled 10% "
      f"enlargement of the ventricle (an image warp), both secondary analyses, the detector and the U-Net followed more than the VLM.")
S3 = (f"Adding LoRA to the vision tower (the image encoder) makes the boxes more accurate. The fine-tuning toolkit leaves the vision tower frozen by "
      f"default. Secondary analysis, two training runs (seed 0 given): mean IoU {f3(loc('vlm_a_vt_ep6')['est'])} against "
      f"{f3(loc('vlm_a_ep6')['est'])} (difference {f3(VTD['est'])}, interval above 0). On the primary measure, {f3(cen('vlm_a_vt_ep6')['est'])} "
      f"against {f3(cen('vlm_a_ep6')['est'])}, not separated on the test set; in a post hoc cross-validation over the {CV['meta']['n_patients']} "
      f"training patients it followed more (difference {f3(VTCV['est'])}, 95% interval [{ci3(VTCV)}]).")
S4 = (f"Adding LoRA to the vision tower also halved the box's jitter and measurement error. Both were computed after the results were known (post "
      f"hoc). Frame-to-frame jitter is {f2(JM['vlm_a_vt_ep6'])} mm against {f2(JM['vlm_a_ep6'])} mm ({JT['n_clips']} test clips, one training run "
      f"of each recipe). The measurement is the rise of the box's bottom edge during contraction, a MAPSE-like reading: it is off by "
      f"{f2(mae('vlm_a_vt_ep6')['est'])} mm instead of {f2(mae('vlm_a_ep6')['est'])} mm. With the tower frozen that reading is worse than giving "
      f"every patient the average value, which is off by {f2(BL['baseline_mae']['est'])} mm; with LoRA on it, it is not separated from that "
      f"baseline.")
SUMMARY = [S1, S2, S3, S4]

ENTRIES = [
    # (name, documents, filled text)
    ("In short: finding 1", ("README",), S1),
    ("In short: finding 2", ("README",), S2),
    ("In short: finding 3", ("README",), S3),
    ("In short: finding 4", ("README",), S4),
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
    ("top caption: the median case's share (main recipe, figures/cases.json)", ("README", "PAGE"),
     f"the median case, chosen by the pre-specified rule, where both recipes follow {pct(MED['ratio_vlm_a_ep6'])} of the change, is"),
    ("median clip: share and jitter", ("README", "PAGE"),
     f"In this view both recipes follow {pct(MED['ratio_vlm_a_ep6'])} of the change."),
    ("median clip: jitter", ("README", "PAGE"),
     f"the jitter of the bottom edge (a post hoc number) is {f1(MEDJ['vlm_a_ep6'])} mm and {f1(MEDJ['vlm_a_vt_ep6'])} mm"),
    ("median clip: views where the main recipe is closer", ("README", "PAGE"),
     f"as it is in {VC['vlm_a_ep6_vs_vlm_a_vt_ep6']['main_smaller']} of the {VC['n_views']} test views"),
    ("worst case among the eligible views", ("README", "PAGE"), f"worst case of the main recipe among {CASES['n_eligible']} test views"),
    ("wall segments: the VLM against the image-blind box (results/test/walls.csv)", ("README",),
     f"lies on the myocardial mask for {wcount('vlm_a_ep6')} of the {WN} boxes (image-blind box {wcount('prior')}). Its mean IoU with the segment "
     f"box, a stricter number that also checks which wall was found, is {f3(wall('vlm_a_ep6', 'iou_segment_box')[0])} (image-blind box "
     f"{f3(wall('prior', 'iou_segment_box')[0])}; difference {f3(wall('vlm_a_ep6', 'iou_segment_box')[3])}, 95% interval "
     f"[{f3(wall('vlm_a_ep6', 'iou_segment_box')[4])}, {f3(wall('vlm_a_ep6', 'iou_segment_box')[5])}])."),
    ("wall segments: the other models", ("README",),
     f"For the vision-tower run these are {wcount('vlm_a_vt_ep6')} of {WN} and {f3(wall('vlm_a_vt_ep6', 'iou_segment_box')[0])}, for the detector "
     f"{wcount('detector')} of {WN} and {f3(wall('detector', 'iou_segment_box')[0])}, and for the U-Net {wcount('unet')} of {WN} and "
     f"{f3(wall('unet', 'iou_segment_box')[0])}."),
]

TABLE1 = [f"| {ROW[a]} | {f3(loc(a)['est'])} | {f3(cen(a)['est'])} [{ci3(cen(a))}] | {f3(cvarm(CVK[a])['est'])} [{ci3(cvarm(CVK[a]))}]"
          f"{' †' if a == 'vlm_a_vt_ep6' else ''} | {f3(warp(a)['est'])} [{ci3(warp(a))}] | {f3(mae(a)['est'])} [{ci3(mae(a))}] |"
          for a in ROW]
TABLE1 += [f"| Image-blind box (one fixed box per view) | {f3(loc('prior')['est'])} | 0 by construction | 0 by construction | 0 by construction | "
           f"{f3(mae('prior')['est'])} [{ci3(mae('prior'))}] |",
           f"| The same rise for every patient (training average) † | not applicable | not applicable | not applicable | not applicable | {f3(BL['baseline_mae']['est'])} [{ci3(BL['baseline_mae'])}] |",
           f"| The same VLM, not fine-tuned | {f3(loc('zeroshot')['est'])} | not interpretable | not run | not run | not interpretable |"]
TABLE2 = [f"| {ROW[a]} | {s1(A[a]['bias_mm'])}; {u1(A[a]['limits_mm'][0])} to {s1(A[a]['limits_mm'][1])} | {f3(ef(a)['est'])} [{ci3(ef(a))}] | {f2(JM[a])} |"
          for a in ROW]
TABLE2 += [f"| Image-blind box (one fixed box per view) | {s1(AG['image_blind_box']['bias_mm'])}; the box does not move | no change, so no correlation | 0 by construction |",
           f"| The same rise for every patient (training average) † | {s1(B['bias_mm'])}; {u1(B['limits_mm'][0])} to {s1(B['limits_mm'][1])} | not applicable | not applicable |",
           f"| Reference boxes | not applicable | {f3(MT['contraction']['vlm_a_ep6']['truth_patient_area_change_spearman_with_EF']['est'])} "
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



def test_the_summary_directions_follow_the_intervals():
    """The direction words of the summary against the stored intervals: 'more accurate' (localization contrasts above 0),
    'not separated' (primary contrasts include 0), 'followed more' (cross-validation and controlled enlargement above 0;
    the post hoc cross-validation of the vision-tower recipe above 0), 'interval above 0' (vision-tower run minus main
    recipe on mean IoU), 'worse than' the average value (main recipe minus baseline above 0), 'not separated from that
    baseline' (vision-tower run minus baseline includes 0), 'halved' (both ratios between 0.40 and 0.55, both post hoc
    contrasts away from 0), and 'about two thirds of the way' (the share between 0.62 and 0.71, its interval above 0)."""
    c = MT["contrasts"]
    inc = lambda ci: ci[0] <= 0 <= ci[1]  # noqa: E731
    for k in ("unet-vlm_a_ep6", "detector-vlm_a_ep6"):
        assert c[k]["lv"]["mean_iou"]["ci"][0] > 0 and inc(c[k]["lv"]["r_sys_centered"]["ci"]) and c[k]["lv"]["r_warp_110"]["ci"][0] > 0, k
    for k in ("P1 (main, ep6): unet - vlm_ep6", "P2 (main, ep6): detector - vlm_ep6"):
        assert CV["contrasts"][k]["lv"]["r_sys_centered"]["ci"][0] > 0, k
    assert VTD["ci"][0] > 0 and inc(c["vlm_a_vt_ep6-vlm_a_ep6"]["lv"]["r_sys_centered"]["ci"]) and VTCV["ci"][0] > 0
    assert BLC["vlm_a_ep6"]["ci"][0] > 0 and inc(BLC["vlm_a_vt_ep6"]["ci"])
    assert 0.40 <= JM["vlm_a_vt_ep6"] / JM["vlm_a_ep6"] <= 0.55 and JC["ci"][1] < 0
    assert 0.40 <= mae("vlm_a_vt_ep6")["est"] / mae("vlm_a_ep6")["est"] <= 0.55
    e = next(x for x in CC["contrasts"] if x["contrast"] == "vlm_a_vt_ep6 - vlm_a_ep6" and x["quantity"] == "bottom_excursion_mm_mae")
    assert e["ci"][1] < 0
    assert 0.62 <= cen("vlm_a_ep6")["est"] <= 0.71 and cen("vlm_a_ep6")["ci"][0] > 0


# ------------------------------------------------------------------ the four tiles of the project page
RAW_PAGE = open(os.path.join(REPO, "index.html"), encoding="utf-8").read()


def _spaced(fragment):
    """Text of an HTML fragment with every tag replaced by a space and whitespace collapsed."""
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", fragment))).strip()


def _tiles():
    body = RAW_PAGE[RAW_PAGE.index('<div class="tiles">'):RAW_PAGE.index('<div class="not">')]
    return [_spaced(t) for t in body.split('<div class="tile">')[1:]]


def _includes_0(ci):
    return ci[0] <= 0 <= ci[1]


CVC = CV["contrasts"]
TILES = [
    f"Where Mean IoU of the left-ventricle box {f2(loc('vlm_a_ep6')['est'])} main recipe "
    f"image-blind box {f2(loc('prior')['est'])} · U-Net {f2(loc('unet')['est'])}",
    f"How much Share of the patient-specific change followed {f2(cen('vlm_a_ep6')['est'])} main recipe "
    f"It follows {f2(unc('vlm_a_ep6')['est'])} of the whole change. Test set: not separated from a U-Net "
    f"({f2(cen('unet')['est'])}) or a detector trained on the same boxes ({f2(cen('detector')['est'])}). "
    f"Cross-validation over the {CV['meta']['n_patients']} training patients, a secondary analysis: the fold U-Nets and "
    f"fold detectors followed more than the fold VLMs.",
    f"Secondary analysis · 2 training runs LoRA also on the vision tower {f2(loc('vlm_a_vt_ep6')['est'])} mean IoU "
    f"{f2(cen('vlm_a_vt_ep6')['est'])} patient-specific share followed The share is not separated from the main recipe on "
    f"the test set.",
    f"Post hoc Error of a box-derived, MAPSE-like measurement {f2(mae('vlm_a_ep6')['est'])} mm main recipe Larger than "
    f"giving every patient the training-average value ({f2(BL['baseline_mae']['est'])} mm). Vision-tower run "
    f"{f2(mae('vlm_a_vt_ep6')['est'])} mm, not separated from that baseline.",
]


@pytest.mark.parametrize("i", range(len(TILES)), ids=["where", "how much", "vision tower", "post hoc"])
def test_page_tiles_equal_the_result_files(i):
    """Each tile, as read, is the expected text with every number filled from the result files (two decimals)."""
    tiles = _tiles()
    assert len(tiles) == len(TILES)
    assert tiles[i] == TILES[i]


def test_page_tile_directions_follow_the_intervals():
    """'not separated' where the interval includes 0; the cross-validation 'followed more' where the fold U-Net and fold
    detector minus fold VLM intervals lie above 0; 'larger than' and 'not separated from that baseline' where the contrasts
    with the average-rise baseline say so; the controlled enlargement of the summary ('followed more') is checked here too."""
    r = lambda name: MT["contrasts"][name]["lv"]["r_sys_centered"]  # noqa: E731
    assert _includes_0(r("unet-vlm_a_ep6")["ci"]) and _includes_0(r("detector-vlm_a_ep6")["ci"])
    assert _includes_0(r("vlm_a_vt_ep6-vlm_a_ep6")["ci"])
    for k in ("P1 (main, ep6): unet - vlm_ep6", "P2 (main, ep6): detector - vlm_ep6"):
        c = CVC[k]["lv"]["r_sys_centered"]
        assert c["interpretable"] and c["ci"][0] > 0, k
    assert CV["interpretable"]["vlm_ep6"]["lv"] and CV["meta"]["n_patients"] == 400 and len(CV["meta"]["folds"]) == 5
    for k in ("unet-vlm_a_ep6", "detector-vlm_a_ep6"):      # the controlled enlargement: 'followed more' in the summary
        w = MT["contrasts"][k]["lv"]["r_warp_110"]
        assert w["interpretable"] and w["ci"][0] > 0, k
    c = {x["contrast"].split(" - ")[0]: x for x in BL["contrasts"]}
    assert c["vlm_a_ep6"]["ci"][0] > 0 and _includes_0(c["vlm_a_vt_ep6"]["ci"])


def _readme_list(heading):
    """The plain text of the bullets that follow a bold heading line of the README."""
    lines = RAW_README.splitlines()
    i = lines.index(heading)
    assert lines[i + 1] == ""
    out = []
    for ln in lines[i + 2:]:
        if not ln.startswith("- "):
            break
        out.append(_plain(ln[2:]).strip())
    return out


def _page_items(fragment):
    return [_plain(x).strip() for x in re.findall(r"<li>(.*?)</li>", fragment, re.S)]


def test_page_summary_equals_the_readme_summary():
    """Each of the four lines above the tiles unfolds on its own: the line is a finding's lead-in and the unfolded
    sentences are the rest of it, so that line plus sentences are the README's finding, word for word; the two lines about
    the vision-tower run carry a label that is visible while folded (secondary analysis; post hoc); the list of what is
    not shown is the README's. Order on the page: the four lines, the tiles, what is not shown."""
    readme = _readme_list("**In short.**")
    assert readme == SUMMARY
    keys = RAW_PAGE[RAW_PAGE.index('<div class="keys">'):RAW_PAGE.index('<div class="tiles">')]
    parts = re.findall(r'<details class="key"><summary>(.*?)</summary>\s*<p>(.*?)</p></details>', keys, re.S)
    assert keys.count("<details") == len(parts) == 4
    tag = r'\s*<span class="tag">([^<]*)</span>'
    labels = [(re.findall(tag, h) or [None])[0] for h, _ in parts]
    assert labels == [None, None, "Secondary analysis", "Post hoc"]
    heads = [_plain(re.sub(tag, "", h)).strip() for h, _ in parts]
    assert [h + " " + _plain(t).strip() for h, (_, t) in zip(heads, parts)] == readme
    leads = [re.match(r"- \*\*(.+?)\*\*", ln).group(1) for ln in RAW_README.splitlines() if ln.startswith("- **") and _plain(ln[2:]).strip() in readme]
    assert heads == [html.unescape(x) for x in leads] and len(leads) == 4
    assert RAW_PAGE.index('<div class="keys">') < RAW_PAGE.index('<div class="tiles">') < RAW_PAGE.index('<div class="not">')
    notshown = _readme_list("**What this does not show.**")
    n = RAW_PAGE[RAW_PAGE.index('<div class="not">'):]
    n = n[:n.index("</div>")]
    assert len(notshown) == 3 and _page_items(n) == notshown
