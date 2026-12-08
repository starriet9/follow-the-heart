# Does a fine-tuned vision-language model's box follow the heart?

`follow-the-heart`: a study on public CAMUS echocardiograms with the analysis fixed in advance.

**[Project page](https://starriet9.github.io/follow-the-heart/)** · [Pre-specification](PRESPEC.md) · [All numbers](results/test/) · [Reproduce](REPRODUCE.md)

![Two echo clips of the same test view, side by side. Left: the box of the VLM tuned with LoRA on its language model. Right: the box of the VLM tuned with LoRA on the vision tower as well. Under each clip, the travel of the bottom edge of the box since end-diastole, frame by frame, with that of the reference box.](figures/clip_two_recipes.gif)

*Left: the main recipe (LoRA on the language model). Right: LoRA also on the vision tower, the model's image encoder (a pre-specified secondary analysis; two training runs, seed 0 shown). The view is the worst case of the main recipe among 28 test views, a post hoc choice, and the jitter printed at each graph is a post hoc number; the median case, chosen by the pre-specified rule, where both recipes follow 81% of the change, is [below](#the-clip-chosen-by-the-rule-fixed-in-advance). What the marks and numbers mean: [About the two pictures](#about-the-two-pictures).*

![Table and plots over all test patients, for the two VLM recipes, a detector, a U-Net and an image-blind box: mean IoU; the share of the patient-specific change followed, on the test set and in cross-validation, as points with interval bars; Bland-Altman plots of a box-derived measurement with limits of agreement; the rank correlation of box-area change with the dataset's ejection fraction; frame-to-frame jitter.](figures/all_patients.png)

A box around the left ventricle can be right on average and still not move with the patient in front of it. This study measures both for a vision-language model (VLM) fine-tuned on box labels: *where* its box is, and *how much* of the change from end-diastole to end-systole the box follows, in particular the part of that change that is specific to each patient. Qwen2.5-VL-7B was tuned with LoRA on 400 patients of the public CAMUS echocardiography dataset and tested once on 50 held-out patients, with the analysis fixed in advance ([`PRESPEC.md`](PRESPEC.md)).

**In short.**

- **Fine-tuning works: the VLM finds the left ventricle.** Mean IoU 0.789 on 50 held-out patients (LoRA on the language model, vision tower frozen: the main recipe), up from 0.055 before fine-tuning (a fixed box that ignores the image scores 0.582). A detector trained on the same boxes and a U-Net are more accurate (0.884).
- **Its box follows each patient's own change about two thirds of the way.** The box follows 0.890 of the whole change from end-diastole to end-systole and 0.649 (95% interval [0.467, 0.812]) of the part that is specific to the patient (the primary measure); on that part it is not separated from the detector (0.709) or the U-Net (0.752). In the cross-validation over the 400 training patients and under a controlled 10% enlargement of the ventricle (an image warp), both secondary analyses, the detector and the U-Net followed more than the VLM.
- **Adding LoRA to the vision tower (the image encoder) makes the boxes more accurate.** The fine-tuning toolkit leaves the vision tower frozen by default. Secondary analysis, two training runs (seed 0 given): mean IoU 0.873 against 0.789 (difference 0.085, interval above 0). On the primary measure, 0.733 against 0.649, not separated on the test set; in a post hoc cross-validation over the 400 training patients it followed more (difference 0.178, 95% interval [0.124, 0.230]).
- **Adding LoRA to the vision tower also halved the box's jitter and measurement error.** Both were computed after the results were known (post hoc). Frame-to-frame jitter is 0.85 mm against 1.69 mm (28 test clips, one training run of each recipe). The measurement is the rise of the box's bottom edge during contraction, a MAPSE-like reading: it is off by 1.84 mm instead of 3.99 mm. With the tower frozen that reading is worse than giving every patient the average value, which is off by 2.31 mm; with LoRA on it, it is not separated from that baseline.

**What this does not show.**

- **Why the vision tower matters.** One ablation with two training seeds shows that it does. The mechanism is the next question.
- **Whether the same holds on other data.** This is one public dataset: one center, apical views, single frames, large structures. Finer structures, other views and other sites are the next test.
- **A measurement of MAPSE.** The MAPSE-like reading is the rise of a box edge, used here to see scatter in millimeters. It is not taken at the mitral annulus and is not validated against MAPSE.

The sentences fixed in advance, every number with its interval, the secondary measures and the post hoc analyses follow.

## Result

Pre-specified analysis; the test set was run once. The sentences below are the fixed sentences of `PRESPEC.md` section 5, filled with the measured numbers ([`results/test/wording.md`](results/test/wording.md)).

Two terms used in them: the *image-blind box* is one fixed box per structure and view (the median reference box of the training patients), and the *patient-specific part* of the change is what remains after the average change of each view and box edge is removed, that is, how one patient's change differs from the average change.

- **Main recipe.** On the CAMUS test set (50 patients, apical two- and four-chamber views, end-diastolic and end-systolic frames), a Qwen2.5-VL-7B tuned with LoRA on its language model, vision tower frozen (the main recipe; "the VLM" below), localizes the left ventricle (mean IoU 0.789; image-blind box 0.582; U-Net 0.884). Between end-diastole and end-systole its boxes follow 0.890 of the change and 0.649 of the patient-specific part of it (U-Net 0.927 and 0.752).
- **Against a U-Net trained on masks.** On the patient-specific part the VLM and the U-Net are not separated (U-Net minus VLM 0.102, 95% interval [-0.039, 0.232]). In the 5-fold cross-validation over the 400 training patients (each patient predicted by models trained on the other 320), U-Net minus VLM on the patient-specific part is 0.175 (95% interval [0.126, 0.226]; patient sampling only, the five fold models taken as fixed). In this secondary analysis the fold U-Nets followed more than the fold VLMs.
- **Against a detector trained on the same boxes.** A detector trained on the same boxes follows 0.709 of the patient-specific part. It is not separated from the VLM (detector minus VLM 0.060, 95% interval [-0.088, 0.202]); this test comparison does not show whether the box labels suffice for more responsiveness than the VLM reached. This is one detector recipe, not a controlled ablation of the differences between the two models; LV mean IoU is 0.789 for the VLM and 0.884 for the detector. In the 5-fold cross-validation over the 400 training patients (each patient predicted by models trained on the other 320), detector minus VLM on the patient-specific part is 0.145 (95% interval [0.098, 0.194]; patient sampling only, the five fold models taken as fixed). In this secondary analysis the fold detectors followed more than the fold VLMs.
- **Secondary analysis: LoRA also on the vision tower** (two training runs of this recipe). With LoRA also on the vision tower the model follows 0.733 of the patient-specific part (vision-tower run minus main recipe 0.083, 95% interval [-0.048, 0.212]) and reaches LV mean IoU 0.873 (vision-tower run minus main recipe 0.085, 95% interval [0.072, 0.096]); seed 0 of each recipe. On the patient-specific part the vision-tower run and the main recipe are not separated.
- **Named secondary measures, test set** (`PRESPEC.md` section 2 names these contrasts and fixes no sentence for them). On the share of the whole change, U-Net minus VLM is 0.037 (95% interval [-0.064, 0.137]) and detector minus VLM is 0.014 (95% interval [-0.094, 0.115]); neither is separated. On the controlled enlargement (a 2D image warp that enlarges the ventricle by 10%; the measure is the share of that known change the boxes follow), the VLM follows 0.573 (95% interval [0.465, 0.684]), the detector 0.745 and the U-Net 0.854; U-Net minus VLM is 0.281 (95% interval [0.164, 0.392]) and detector minus VLM is 0.172 (95% interval [0.054, 0.284]). On this measure the U-Net and the detector followed more than the VLM. The U-Net's training augmentation includes scaling by 0.9 to 1.1, which covers this warp (`SPEC.md` section 4); the detector uses no geometric augmentation. The vision-tower run follows 0.707; vision-tower run minus main recipe is 0.133 (95% interval [0.011, 0.256]), a contrast that is in the result files and was not among the named ones. On the patient-specific part, U-Net minus detector is 0.042 (95% interval [-0.030, 0.111]), not separated. At the other training length (3 epochs), U-Net minus VLM is 0.144 (95% interval [0.012, 0.266]) and detector minus VLM is 0.101 (95% interval [-0.036, 0.222]): at that length the U-Net followed more than the VLM, and the detector and the VLM are not separated.
- **Wall segments, the secondary target** (`SPEC.md` section 3; every number in [`results/test/walls.csv`](results/test/walls.csv)). Each test frame has two mid-wall segment boxes built from the expert myocardial mask (400 boxes). By the rule of [1], the center of the VLM's box lies on the myocardial mask for 372 of the 400 boxes (image-blind box 256). Its mean IoU with the segment box, a stricter number that also checks which wall was found, is 0.570 (image-blind box 0.312; difference 0.258, 95% interval [0.223, 0.294]). For the vision-tower run these are 394 of 400 and 0.718, for the detector 400 of 400 and 0.731, and for the U-Net 397 of 400 and 0.744. No contrast between models was named for this target.

After the test results were known (post hoc; none of these analyses changes or replaces a sentence above):

- **Cross-validation of the vision-tower recipe** ([plan](posthoc/vt_cv/PLAN.md), committed and pushed before the fold models were trained). In a post hoc 5-fold cross-validation of the vision-tower recipe over the 400 training patients (planned after the test results were known), vision-tower minus main recipe on the patient-specific part is 0.178 (95% interval [0.124, 0.230]; patient sampling only, the five fold models taken as fixed). In this post hoc analysis the vision-tower fold models followed more than the main-recipe fold models.
- **A box-derived measurement** ([details](posthoc/contraction_contrasts/README.md)). The rise of the box's bottom edge from end-diastole to end-systole is a box-derived, MAPSE-like quantity (MAPSE: mitral annular plane systolic excursion; the result files call it bottom-edge excursion).
  - *Errors.* On the test set its mean absolute error is 3.986 mm for the main recipe, 1.842 mm for the vision-tower run, 1.853 mm for the detector and 1.380 mm for the U-Net; these per-model values belong to the pre-specified analysis. The paired difference was computed post hoc: vision-tower run minus main recipe is -2.143 mm (95% interval [-2.852, -1.499]).
  - *Against an average-rise baseline.* A predictor that gives every patient the average rise of the training patients (one value per view type) has an error of 2.310 mm (95% interval [1.870, 2.772]); this baseline was added on 2026-11-29, after a reading of the repository by an AI agent without access to the working context asked for it. Against it, the main recipe's error is larger (main recipe minus baseline 1.676 (95% interval [0.781, 2.716])), the vision-tower run and the detector are not separated from it (-0.467 (95% interval [-1.074, 0.181]) and -0.457 (95% interval [-1.083, 0.223])), and the U-Net's error is smaller (-0.930 (95% interval [-1.505, -0.312])).
  - *Agreement* ([details](posthoc/agreement/README.md)). The same errors as a Bland-Altman agreement analysis [6] (computed post hoc, descriptive, without intervals): the bias and the 95% limits of agreement (bias ± 1.96 SD) of box-derived minus reference are +0.6 mm and −11.0 to +12.3 mm for the main recipe, −0.2 mm and −5.7 to +5.3 mm for the vision-tower run, −0.4 mm and −6.2 to +5.5 mm for the detector, −0.3 mm and −5.0 to +4.3 mm for the U-Net, and +0.6 mm and −5.3 to +6.5 mm for the average-rise baseline; the reference rise is 7.8 mm on average. The figure prints the half-width of these limits (±11.6, ±5.5, ±5.8, ±4.6 and ±5.9 mm). No ordering of the models is read from the limits; the contrasts with intervals are those of the errors above. In the figure the difference is plotted against the reference rather than against the mean of the two, a debated choice ([7] argues against it, [8] for it when one method is a reference): the predictions are noisier than the reference, and a plot against the mean then tilts the cloud. The limits do not depend on this choice.
  - *View by view.* The main recipe's error is larger than the vision-tower run's in 64 of the 100 test views, smaller in 32 and equal in 4; it exceeds 5 mm in 26 views (vision-tower run 5, detector 8, U-Net 4).
  - *Display choice.* The bottom-edge rise was chosen for display after the test results were known, and so was the row of the figure that sets the box-area change against the dataset's ejection fraction (next item). Of the five box-derived quantities of the analysis, the same post hoc contrast is separated for four; for the ratio of box-area change, the quantity of the pre-specified Consequence sentence, it is 0.087 (95% interval [-0.013, 0.190]), not separated. All are in [`contrasts.md`](posthoc/contraction_contrasts/results/contrasts.md).
- **Box-area change and ejection fraction.** Over the 50 test patients, the rank correlation of a patient's box-area change (mean of the two views) with the dataset's ejection fraction is 0.483 (95% interval [0.216, 0.706]) for the main recipe, 0.723 ([0.537, 0.841]) for the vision-tower run, 0.749 ([0.571, 0.865]) for the detector and 0.797 ([0.647, 0.891]) for the U-Net; for the reference boxes it is 0.890 ([0.792, 0.939]). These per-model values belong to the pre-specified analysis (`SPEC.md` section 5, item 7). Computed post hoc: vision-tower run minus main recipe 0.240 (95% interval [0.015, 0.473]). The box-area change is box-derived; it is not an ejection fraction.
- **Frame-to-frame jitter** ([details](posthoc/clip_jitter/README.md)). Every frame of a clip is a separate query, so nothing ties the box of one frame to the box of the next. For the 28 clips of the clip rule (good-quality four-chamber test views), the jitter of the bottom edge (the standard deviation of its position around its local trend, estimated from second differences; no reference is used) is 1.69 mm for the main recipe, 0.85 mm for the vision-tower run, 0.52 mm for the detector and 0.33 mm for the U-Net, and 0.09 mm for the dataset's reference boxes (whose intermediate frames are of undocumented provenance); main recipe minus vision-tower run 0.83 mm (95% interval [0.34, 1.23]), larger in 26 of the 28 clips. Jitter measures steadiness, not accuracy: a box that never moves has none. *Departure from `PRESPEC.md` section 6*, which says: "Clip inference is display-only and used in no metric." This one number is computed from the clip predictions. It was defined after the test results were known and after the clips had been viewed, with no plan written beforehand (`PRESPEC.md` section 8, item 14).

### About the two pictures

- **Clip.** One test view from end-diastole to end-systole, slowed; every frame is a separate query to the model. Left: the main recipe. Right: LoRA also on the vision tower (secondary analysis; two training runs, seed 0 shown). Dashed box: reference. Thin line: the dataset's outline (expert at end-diastole and end-systole; intermediate frames of undocumented provenance). Shaded: the area that belongs to only one of the two boxes. The large number is the share of the reference box's change from end-diastole to end-systole that the model's box follows in this view (four edges; the statistic of the rule in `PRESPEC.md` section 6; 100% is all of it, a negative value means the box moved the other way); under it is the IoU at the end-systolic test frame. The graph shows how far the bottom edge of the box has traveled since end-diastole, with the reference box dashed; the bracket at its end is the distance between the two at the end-systolic test frame, which is the error of the box-derived measurement in the figure. These three numbers come from the two test frames, as in the analysis. The jitter in the heading of the graph comes from the displayed frames and uses no reference (see *Frame-to-frame jitter* above). The view is the worst case of the main recipe among the 28 eligible test views (the lowest value of the statistic of the rule in `PRESPEC.md` section 6). Showing it is a post hoc choice, and it is not a typical view: in the figure it is the ringed dot "top clip", outside the main recipe's limits of agreement. The case chosen by the rule fixed in advance is [below](#the-clip-chosen-by-the-rule-fixed-in-advance).
- **Figure.** The vision-tower column is a secondary analysis (two training runs; seed 0 shown), and so is the cross-validation. WHERE: LV mean IoU on the test set. HOW MUCH: the share of the patient-specific part of the change that the boxes follow, drawn as points with 95% interval bars on one axis that starts at 0.4 (filled: test set, 50 patients; hollow: cross-validation, 400 patients, post hoc for the vision-tower recipe); the intervals are in the table below. AGREEMENT WITH THE REFERENCE (post hoc; chosen for display after the results): a Bland-Altman plot [6] of the box-derived bottom-edge rise, one dot per test view, with the 95% limits of agreement as a band; under each panel are the half-width of the limits, the bias, and the mean absolute error of the pre-specified analysis. The image-blind box does not move, so it misses the whole rise; under it are the values for giving every patient the average rise of the training patients (post hoc), and the dotted lines in the four panels are the limits of agreement of that baseline, drawn for comparison. Only the main recipe's band is wider than theirs (±11.6 against ±5.9 mm); a band shifted against the dotted lines reflects a different bias. No ordering is read from them. The two rings mark the views of the two clips. CORRELATION WITH EJECTION FRACTION: the rank correlation of the box-area change (box-derived; it is not an ejection fraction) with the dataset's ejection fraction; the values belong to the pre-specified analysis, and the row was chosen for display after the results. FRAME-TO-FRAME JITTER: post hoc, from the 28 clips (see above). The controlled enlargement is not in the figure; it is in the table below.

## Numbers

Left ventricle. Brackets are 95% intervals from a patient-level bootstrap.

| Model | Mean IoU, test | Patient-specific part followed, test (50) | Same, cross-validation (400) | Controlled enlargement followed, test | Bottom-edge rise, error in mm, test ‡ |
|---|---|---|---|---|---|
| Image-blind box (one fixed box per view) | 0.582 | 0 by construction | 0 by construction | 0 by construction | 7.780 [7.050, 8.458] |
| The same rise for every patient (training average) † | not applicable | not applicable | not applicable | not applicable | 2.310 [1.870, 2.772] |
| The same VLM, not fine-tuned | 0.055 | not interpretable | not run | not run | not interpretable |
| VLM, main recipe (LoRA on the language model) | 0.789 | 0.649 [0.467, 0.812] | 0.646 [0.599, 0.692] | 0.573 [0.465, 0.684] | 3.986 [3.189, 4.925] |
| VLM, LoRA also on the vision tower | 0.873 | 0.733 [0.602, 0.842] | 0.824 [0.784, 0.863] † | 0.707 [0.660, 0.753] | 1.842 [1.432, 2.273] |
| Detector trained on the same boxes | 0.884 | 0.709 [0.594, 0.812] | 0.791 [0.758, 0.823] | 0.745 [0.708, 0.780] | 1.853 [1.403, 2.335] |
| U-Net trained on masks | 0.884 | 0.752 [0.640, 0.850] | 0.821 [0.789, 0.851] | 0.854 [0.819, 0.883] | 1.380 [1.044, 1.753] |

"Not applicable": giving every patient the same rise yields one number per view type and no box, so only the error of that number exists. † Post hoc. ‡ The per-model errors belong to the pre-specified analysis; the choice of this quantity for the table and the figure was made after the results were known.

"Not interpretable": responsiveness and box-derived quantities are reported only for a model whose mean IoU exceeds that of the image-blind box. The model that was not fine-tuned declined 106 of the 200 left-ventricle queries. The image-blind box does not move, so its error is the rise itself. Every table of the test run is in [`results/test/`](results/test/), the cross-validation in [`results/cv/`](results/cv/).

Agreement, ejection fraction and jitter (the columns marked † were computed post hoc):

| Model | Bottom-edge rise: bias; 95% limits of agreement, mm † | Box-area change against the dataset's EF, rank correlation (50 patients) ‡ | Jitter of the bottom edge, mm (28 clips) † |
|---|---|---|---|
| Image-blind box (one fixed box per view) | −7.8; the box does not move | no change, so no correlation | 0 by construction |
| The same rise for every patient (training average) † | +0.6; −5.3 to +6.5 | not applicable | not applicable |
| VLM, main recipe (LoRA on the language model) | +0.6; −11.0 to +12.3 | 0.483 [0.216, 0.706] | 1.69 |
| VLM, LoRA also on the vision tower | −0.2; −5.7 to +5.3 | 0.723 [0.537, 0.841] | 0.85 |
| Detector trained on the same boxes | −0.4; −6.2 to +5.5 | 0.749 [0.571, 0.865] | 0.52 |
| U-Net trained on masks | −0.3; −5.0 to +4.3 | 0.797 [0.647, 0.891] | 0.33 |
| Reference boxes | not applicable | 0.890 [0.792, 0.939] | 0.09 |

"Not applicable" as above (no box, so no box-area change and no clip); the reference boxes are not compared with themselves. ‡ As above: the values belong to the pre-specified analysis, and the choice to show this quantity was made after the results were known. The model that was not fine-tuned is left out of this table: its box-derived quantities are not interpretable, and no jitter was computed for it.

The between-frame correlation of the EchoLens preprint [1] (its Fig. 2b, "image responsiveness") is reported for every model in `results/test/fig2b.csv`. For the left ventricle (center x / center y / width / height) it is 0.08 / -0.02 / -0.01 / 0.06 without fine-tuning (94 of 200 frames answered), 0.90 / 0.93 / 0.86 / 0.87 for the main recipe, 0.97 / 0.98 / 0.94 / 0.96 for the vision-tower run, 0.98 / 0.98 / 0.95 / 0.96 for the detector and 0.97 / 0.98 / 0.95 / 0.96 for the U-Net.

## How "follows" is measured

For each patient and view, each of the four box edges moves by some amount between end-diastole and end-systole. The same movement is computed for the model's boxes and for the reference boxes.

- **Share of the change followed** (uncentered R_sys): the slope of predicted on reference movement, Σ Δpred·Δtrue / Σ Δtrue², pooled over edges, views and patients. 1 means the boxes follow all of it.
- **Share of the patient-specific part followed** (centered R_sys, the primary measure): the average movement of each view and edge is removed from both sides before the slope is taken. A model that gave every patient the average systolic change would score 0, as the image-blind box does. What is left is how one patient's change differs from the average change.
- Noise in the reference boxes lowers every slope, so a value of 1 is not expected even from a perfect model; the U-Net value is given as a practical reference.
- **These shares are slopes.** A slope says how much of the reference movement the predicted movement reproduces on average. It does not penalize scatter around that line. Example, bottom edge, main recipe: the slope on the patient-specific part is 1.015 (95% interval [0.522, 1.347]), while the mean absolute error of the same movement is 3.986 mm and its correlation with the reference is 0.504. The error of the box-derived measurement is the measure here that sees this scatter.

A controlled 2D image warp that enlarges the ventricle by 10% gives a second responsiveness measure (R_warp): the share of that known change the boxes follow, computed on every test frame. It is an image warp, not an anatomical change. A warp that shrinks the ventricle by 10% is a sensitivity analysis (`results/test/contrasts.csv`).

## The clip chosen by the rule fixed in advance

![Two echo clips of the median case of the main recipe, side by side, one per VLM recipe.](figures/clip_median_case.gif)

The median case of the main recipe (`PRESPEC.md` section 6): among the eligible four-chamber test views, the one whose share of the change followed by the main recipe is the median. Left: the main recipe (LoRA on the language model). Right: LoRA also on the vision tower (secondary analysis; two training runs, seed 0 shown). The outline is the dataset's (expert at end-diastole and end-systole; intermediate frames of undocumented provenance). In this view both recipes follow 81% of the change. The IoU at the end-systolic test frame is 0.87 for the main recipe and 0.96 for the vision-tower run, and the jitter of the bottom edge (a post hoc number) is 1.0 mm and 0.4 mm. At the end of the graph the main recipe's box is 0.8 mm from the travel of the reference box and the vision-tower run's 1.5 mm: in this view the main recipe's box-derived measurement is the closer one, as it is in 32 of the 100 test views (a post hoc count). In the figure this view is the ringed dot "median clip".

## The pre-specified paragraph in full

`PRESPEC.md` fixes the sentences and their order; the whole paragraph in its fixed order is in [`results/test/wording.md`](results/test/wording.md).

<details>
<summary>The remaining fixed sentences, with the numbers as measured (training length, second seeds, localization, left atrium, one patient left out, label source, limits)</summary>

- **Training length.** At 3 epochs the VLM follows 0.608 of the patient-specific part (mean IoU 0.787); on the patient-specific part, 6 epochs minus 3 epochs is 0.041 (95% interval [-0.030, 0.113]).
- **Second seed.** With a second training seed the VLM follows 0.659 of the patient-specific part; U-Net minus VLM and detector minus VLM are 0.093 and 0.050 against the seed-0 comparators, and 0.068 and 0.088 against the seed-1 comparators.
- **Vision tower, comparators.** U-Net minus vision-tower run is 0.019 (95% interval [-0.048, 0.080]) on the patient-specific part and 0.011 (95% interval [0.003, 0.019]) on LV mean IoU; detector minus vision-tower run is -0.023 (95% interval [-0.102, 0.047]) and 0.011 (95% interval [0.004, 0.018]). On the patient-specific part the U-Net and the vision-tower run are not separated.
- **Vision tower, second seed.** A second training seed of the vision-tower recipe follows 0.733 of the patient-specific part and reaches LV mean IoU 0.873. Averaged over the two seeds of each recipe, vision-tower minus main recipe on the patient-specific part is 0.078 (95% interval [-0.033, 0.184]); U-Net minus the mean of the two vision-tower seeds is 0.019 (95% interval [-0.043, 0.077]).
- **Localization.** On LV mean IoU, detector minus VLM is 0.096 (95% interval [0.082, 0.108]) and U-Net minus VLM is 0.096 (95% interval [0.081, 0.110]). For localization, the box labels were sufficient for more than the VLM reached.
- **Comparator seeds.** With the other two detector seeds, detector minus VLM on the patient-specific part is 0.098 and 0.078, and 0.079 (95% interval [-0.062, 0.215]) against the mean of the three seeds; for the U-Net, 0.077 and 0.104, and 0.094 (95% interval [-0.049, 0.230]).
- **Left atrium.** For the left atrium, comparator minus VLM on the patient-specific part is 0.284 (95% interval [0.072, 0.513]) for the detector and 0.302 (95% interval [0.050, 0.561]) for the U-Net; on mean IoU, 0.130 (95% interval [0.110, 0.151]) and 0.130 (95% interval [0.110, 0.152]).
- **One patient left out.** Leaving out any one patient, U-Net minus VLM on the patient-specific part ranges from 0.077 to 0.128, and detector minus VLM from 0.033 to 0.086.
- **Consequence.** The box-area change implied by the VLM's boxes is 0.859 (95% interval [0.745, 0.972]) of the true box-area change (U-Net 0.985).
- **Label source.** For LV localization, a VLM trained on 100 expert-labeled and 300 detector-labeled patients was within 0.02 mean IoU of the VLM trained on 400 expert-labeled patients (400-expert run minus mixed run -0.002, 95% interval [-0.012, 0.007]; one run each).
- *Not a fixed sentence: the same pair on R_sys, the other measure `PRESPEC.md` names for it.* 400-expert run minus mixed run is 0.123 (95% interval [-0.005, 0.263]) on the patient-specific part, not separated, and 0.102 (95% interval [0.031, 0.173]) on the whole change; the mixed run follows 0.527 of the patient-specific part.
- **Limits.** The intervals reflect the sampling of patients for these trained models, not run-to-run training variation. Noise in the reference boxes lowers every slope, so a value of 1 is not expected even from a perfect model; the U-Net value is given as a practical reference.
- *Not a fixed sentence: a count `PRESPEC.md` promised as information.* All 200 test frames have a left-atrium mask here; the preprint [1] reports 197 for its 50 CAMUS test patients, so the two sets may differ (`results/test/la_count.json`). Nothing in the analysis depends on it.

</details>

## Design in brief

- **Data.** CAMUS: 400 / 50 / 50 patients for training / validation / test; apical two- and four-chamber views; end-diastolic and end-systolic frames. Reference boxes are the bounding boxes of the expert masks.
- **Models.** An image-blind box (the median reference box of each structure and view, fitted on the training split); Qwen2.5-VL-7B without fine-tuning; Qwen2.5-VL-7B with LoRA on the language model, vision tower frozen (the main recipe); the same with LoRA on the vision tower as well (same data, seed, steps, prompt and output format); a detector trained on the same boxes (torchvision Faster R-CNN R50-FPN, COCO-pretrained); a U-Net trained on the masks.
- **Why two recipes.** The main recipe keeps the vision tower frozen (`freeze_vision_tower: true`), which is also the default of the fine-tuning toolkit (LLaMA-Factory, main branch, checked 2026-11-28). The vision-tower recipe is one ablation of that setting.
- **Statistics.** Patient-level bootstrap, 2,000 resamples, percentile 95% intervals, paired contrasts on the same resamples. An interval that includes 0 is reported as "not separated"; it is not evidence that two models are equal.
- **What was fixed in advance.** Endpoints, statistics, the sentences for each possible outcome, the order of the test session and the rule for the displayed case (`PRESPEC.md`, frozen in commit `3867a62` before the test set was opened). Section 8 of that file logs every deviation and everything added afterwards.

## Limits and scope

- One center, one vendor, apical views, single frames, large structures. Nothing beyond that is claimed.
- One base model, boxes written as text, LoRA. The vision-tower recipe is one ablation, trained with two seeds. No architectural claim is made.
- The detector comparison is one recipe. It cannot identify which part of the VLM setup limits responsiveness.
- Box-derived numbers are proxies, not clinical measurements.
- The post hoc analyses are labeled as such; the vision-tower cross-validation uses the training patients of this study, and its fold models are trained on 320 patients, not 400.
- Research prototype, not for clinical use.

## Relation to prior work

- The EchoLens preprint [1] reports that structure localization "does not emerge from the pretraining of current vision-language models" and that the boxes of off-the-shelf VLMs "did not track image content" (its Fig. 2b). It leaves the fine-tuned case open: "We did not fine-tune vision-language models on our annotations". This study takes up that case on public data.
- The image-responsiveness measure of [1] is a between-frame correlation. Here it is reported for every model, next to paired within-patient and controlled changes reported as a slope.
- Base model, LoRA rank, learning rate, scheduler, warmup and toolkit are those of EchoAtlas [2] (the -Instruct checkpoint here; [2] does not state the variant); the number of epochs, the batch layout, the input and the task differ (`SPEC.md` section 8 lists each item). [2] does not state whether its vision tower was trained.
- UMind-VL [4] fine-tunes a general ultrasound VLM with LoRA and reports pooled cardiac segmentation with CAMUS among its training sources.
- Numbers from [1] and [2] are not placed beside the numbers here, and no ranking is made.

## Reproduce

Commands for the environment, the data, the analyses, the figures and the tests, and what each needs, are in [`REPRODUCE.md`](REPRODUCE.md). The code, the result files and the saved predictions of every model ([`predictions/`](predictions/)) are in this repository; a CAMUS copy is fetched from the dataset's source by `scripts/download_camus.py`. With the two, every number of the result files, the figure and the clips can be recomputed without a GPU and without running a model. The trained weights are not released; their checksums ([`weights.sha256`](weights.sha256)) were committed with the freeze commit, before the test run. The test session's own records (stage logs and times, the check of the weights, the pre-flight check, the software versions) are in [`predictions/test/`](predictions/test/); they are what the session wrote, not independent proof.

## Where to look

| Path | Content |
|---|---|
| `SPEC.md` | Design, models, metrics, relation to prior work, references; unchanged since the freeze, so it describes the study as planned |
| `PRESPEC.md` | The frozen plan: endpoints, statistics, the sentences for each outcome, what was seen before the freeze, the log of deviations |
| `results/test/` | The single test run: tables, `metrics.json`, the filled sentences (`wording.md`) |
| `results/cv/` | The pre-specified 5-fold cross-validation |
| `predictions/` | The saved box predictions of the test run and of the cross-validations (no image, no mask), with the test session's own records: stage logs and times, the weight and pre-flight checks, software versions and checksum lists |
| `reproduce/` | Rebuilds the inputs of the analyses from a CAMUS download and `predictions/` |
| `posthoc/vt_cv/` | Post hoc cross-validation of the vision-tower recipe: plan, code, results |
| `posthoc/contraction_contrasts/` | Post hoc paired contrasts of the box-derived quantities |
| `posthoc/agreement/` | Post hoc bias and limits of agreement of the box-derived bottom-edge rise |
| `posthoc/clip_jitter/` | Post hoc frame-to-frame jitter of the clip predictions (a declared departure from `PRESPEC.md` section 6) |
| `index.html` | The project page (served at the address above) |
| `scripts/`, `src/fth/` | Data preparation, training and inference pipeline, analysis, figures |

## Data and licenses

- Code: MIT (`LICENSE`).
- CAMUS is distributed under CC BY-NC-SA 4.0 by its authors [3]. No CAMUS file is redistributed here; `scripts/download_camus.py` fetches the dataset from its source.
- The figures and clips in `figures/` contain CAMUS frames (cropped, slowed, boxes and outlines overlaid) and are shared under CC BY-NC-SA 4.0.
- The predictions in `predictions/` are derived from CAMUS and are shared under CC BY-NC-SA 4.0.
- Trained model weights are not released.

## How this was made

I set the question and the direction, designed the workflow, and decided which experiments to run and to add, what to fix in advance, and when to open the test set. I used AI coding agents to write the code and run the experiments, and went through the core analysis code myself. I wrote the documents and made the figures with them, revising both over many rounds. I had separate agents review the work without access to the working context. I remain responsible for every claim.

Jun-Young Cha, DDS, PhD · [Google Scholar](https://scholar.google.com/citations?user=3o4upREAAAAJ)

## References

1. Mahmoudi E, Pecco N, Sheashaa H, et al. Expert-level localization of fine-grained cardiac structures across the transthoracic echocardiogram. medRxiv 2026. doi:10.64898/2026.11.10.26367643.
2. Chao C-J, Asadi M, Li L, et al. EchoAtlas: A Conversational, Multi-View Vision-Language Foundation Model for Echocardiography Interpretation and Clinical Reasoning. medRxiv 2026. doi:10.64898/2026.03.14.26348388.
3. Leclerc S, Smistad E, Pedrosa J, et al. Deep Learning for Segmentation Using an Open Large-Scale Dataset in 2D Echocardiography. IEEE Trans Med Imaging 2019;38(9):2198–2210. doi:10.1109/TMI.2019.2900516.
4. Chen D, Zhao Z, Zhang K, et al. UMind-VL: A Generalist Ultrasound Vision-Language Model for Unified Grounded Perception and Comprehensive Interpretation. arXiv:2511.22256.
5. Bai S, Chen K, Liu X, et al. Qwen2.5-VL Technical Report. arXiv:2502.13923. Model: `Qwen/Qwen2.5-VL-7B-Instruct` (Apache-2.0).
6. Bland JM, Altman DG. Statistical methods for assessing agreement between two methods of clinical measurement. *Lancet* 1986;1(8476):307–310.
7. Bland JM, Altman DG. Comparing methods of measurement: why plotting difference against standard method is misleading. *Lancet* 1995;346(8982):1085–1087. doi:10.1016/s0140-6736(95)91748-9.
8. Krouwer JS. Why Bland–Altman plots should use X, not (Y+X)/2 when X is a reference method. *Stat Med* 2008;27(5):778–780.
