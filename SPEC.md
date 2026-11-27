# SPEC — Does a fine-tuned VLM follow the heart?

Box grounding on CAMUS with an image-blind control and a within-patient change test.
This file is the design. `PRESPEC.md` fixes the endpoints, gates and headline wording before the test set is run.

**Summary.**
- **Question.** A VLM fine-tuned on box labels can put its box on the right structure. When the same patient's image changes by a known amount, how much of that change do its boxes follow, compared with a detector trained on the same boxes and with a segmentation model?
- **Data.** CAMUS (public): 400 / 50 / 50 patients for training / validation / test; apical views; ED and ES frames.
- **Arms.** Image-blind prior box, zero-shot VLM, LoRA-tuned VLM at two training lengths, a detector trained on the same boxes, a U-Net trained on masks. Added for precision and interpretation: a 5-fold cross-validation over the training patients, a vision-tower ablation, a second seed, and a label-source side experiment if time allows.
- **Primary endpoints.** Centered within-patient responsiveness from ED to ES for the LV. P1 (size of the gap): U-Net minus tuned VLM. P2 (same labels, different model): detector minus tuned VLM. Precondition: the tuned VLM beats the image-blind prior on LV mean IoU.
- **Discipline.** The test set is run once, after `PRESPEC.md` is frozen. The VLM's training length is set by a rule fixed in advance. Patient-level paired bootstrap.
- **Scope.** One center, one vendor, apical views, single frames, large structures. Research prototype, not for clinical use.

**Status and history.** A validation-split pilot (zero-shot, one LoRA run at 1 and 3 epochs, a U-Net) preceded this document and informed the endpoints, the prompt and the settings. Its numbers, and the design changes made after it, are listed in `PRESPEC.md` section 7. No arm of this study has been run on the test set. Earlier contact with test patients, all outside this study's arms: file-integrity checks; an unrelated public model evaluated on their clips in an abandoned earlier design, with EF and image-quality labels read; one aggregate count over a patient range that included them. None informed a design choice. From here on, no setting is changed on validation results except through the written rules in `PRESPEC.md`.

## 1. Background and question

A vision-language model (VLM) that outputs a box can be scored on where the box is. A measurement derived from boxes needs more: the box must move when the anatomy moves, and by the right amount. A model may do the first without the second. A box that is roughly right on every frame can still follow only part of a change. This study measures both, on public echocardiography data, for a VLM fine-tuned on box labels.

Structures in standardized medical views sit in predictable places, so a box drawn without looking at the image already overlaps its target. Every localization number here is therefore read against an image-blind prior box. Responsiveness is read against 0, which is what that prior scores, and against a segmentation model.

Three questions:

1. **How much.** Once the tuned VLM localizes, how much of a known change in the same patient's image do its boxes follow? Two changes are used: the real change from end-diastole to end-systole, and a controlled 2D image warp that enlarges a chamber by a factor of 1.10 (linear; area × 1.21). What does a shortfall do to numbers computed from the boxes?
2. **Same labels, different model.** Does a standard detector trained on the identical images and boxes follow more than the VLM? If it does, box labels on these images suffice for more responsiveness than the VLM reached; the comparison does not identify which difference between the two models is responsible.
3. **Training length.** How do localization and responsiveness change when the VLM is trained twice as long?

Localization against the image-blind prior is the precondition for these questions and is reported for every arm. It is not posed as a question of its own. Two additions help interpretation: a VLM arm with LoRA on the vision tower as well, and, if time allows, a label-source experiment (does a VLM trained partly on detector-generated boxes localize as well as one trained on expert-derived boxes only?).

**Correlation and slope.** A between-frame correlation between predicted and true deviations tells whether boxes move with the image. It does not tell by how much: a model that moves in the right direction but half as far has correlation 1 and slope 0.5. We use paired within-patient and controlled changes and report a slope, the fraction of a known change that the box follows. The between-frame correlation is reported beside it. Section 8 relates this to prior work.

## 2. Data

- CAMUS [3]: 500 patients, apical two- and four-chamber views (A2C, A4C), expert masks at end-diastole (ED) and end-systole (ES) for the left ventricular (LV) cavity, LV myocardium and left atrium (LA).
- Split: the public `database_split` lists (400 / 50 / 50 patients). The providers describe them as the split used in [3], with a few later corrections. Training 1,600 frames, validation 200, test 200. We call the last one "the CAMUS test set of 50 patients (`database_split` testing list)". [1] also reports 200 frames from "its 50 test patients" but does not name the list, so identity with ours is unverified.
- Test set: sealed until `PRESPEC.md` is frozen, then run exactly once. The training server never receives test patients.
- Frames: transposed so the apex is up, no left-right flip. VLM and detector input: long side 560 px, aspect ratio kept, both sides multiples of 28. All metrics use coordinates normalized by image width and height.
- Half-sequences are used for display only (GIF), in no metric. Their intermediate-frame masks have no documented provenance. Direction (ED→ES) comes from the `.cfg` indices; some sequences are stored ES→ED. A sequence whose `.cfg` indices disagree with its ED and ES files (one found in the training split) is not used.

## 3. Targets

One box per structure per frame, derived from the expert masks.

- **Primary:** LV cavity and LA, tight boxes around the masks.
- **Secondary, walls.** [1] scores per-wall boxes on CAMUS against the myocardial mask. CAMUS has no per-wall labels, so we build two mid-wall segment boxes per frame from the myocardial mask: take the long axis from the LV apex to the midpoint of the base, keep the myocardial pixels in the middle third along it, split them by side of the axis, and take the tight box per side (code: `src/fth/walls.py`). Names: mid interventricular septum and mid LV lateral wall (A4C); mid LV inferior and mid LV anterior wall (A2C). Sides are assigned by a fixed image-side rule. In A4C the septum is the image-left wall: the right ventricle lies on that side in the training and validation frames (intensity check on 450 frames and visual check; `results/orientation_check.json`). In A2C the image-left wall is taken as inferior and the image-right wall as anterior; this assumes the standard display and was not verified from the images. The expert myocardial mask often continues past the edge of the ultrasound sector on the image-right side, so about a quarter of the image-right wall boxes extend beyond the visible sector.
- **Gate W0 (CPU, before any GPU run):** the wall target is used only if the construction passes fixed existence and center-in-mask thresholds on training and validation frames and a human check of overlays (`PRESPEC.md`). Otherwise it is replaced by the tight box around the whole myocardium, scored by IoU only, because a box around a ring has its center in the cavity.

## 4. Arms

| # | Arm | Supervision | Recipe |
|---|---|---|---|
| 0 | Prior | training boxes | Per structure and view, the median of each normalized box coordinate over the training frames, ED and ES pooled. Image-blind. A second prior fitted on the evaluated frames is shown for reference only. |
| 1 | Zero-shot VLM | none | Qwen2.5-VL-7B-Instruct [5], one query per structure, greedy decoding. Its box coordinate convention is checked on synthetic rectangles first. |
| 2 | **VLM-A** | 400 patients, expert-derived boxes | LoRA on the language model, vision tower and projector frozen, seed 0, LLaMA-Factory. Two stages of 3 epochs; the second continues the first with a new cosine cycle. Adapter saved after each epoch. Main recipe: 6 epochs, with a fallback rule to 3 (`PRESPEC.md`). |
| 3 | Detector | same frames, same boxes | torchvision Faster R-CNN R50-FPN, COCO-pretrained, no flip or other geometric augmentation, top-scoring box per class. The same-label comparator. |
| 4 | U-Net | same frames, masks | Segmentation with augmentation; box from the largest connected component; wall boxes by applying the reference construction to the predicted mask. Mask-supervised upper reference. |
| 5 | VLM-A-vt | as VLM-A | As VLM-A, with LoRA also on the vision tower. Run if it fits GPU memory. |
| 6 | VLM-B (optional) | first 100 lines of the training list, expert-derived boxes | As VLM-A with the same number of optimizer steps. |
| 7 | VLM-C (optional) | those 100 patients + the other 300 labeled by a detector trained on the 100 | As VLM-A, same number of optimizer steps. A frame-structure with no detector box is left out of training and counted. The labeling detector's own scores are reported. |

All numeric settings are listed in `PRESPEC.md` section 1; those that were in the code but not yet in its draft when training started are marked in its section 8. Every model is one model for all structures and both views. There is no early stopping: the VLM's training length is one of two pre-set lengths, chosen by the rule in `PRESPEC.md`, and both are reported.

Other runs: VLM-A seed 1 (both stages); detector and U-Net seeds 1 and 2; VLM-A-vt seed 1 (added after the validation result of VLM-A-vt). The optional label-source arms (rows 6 and 7) were trained (`PRESPEC.md` section 1). The primary analysis is seed 0 at the main recipe. The order in which runs are dropped if compute or time runs short is fixed in `PRESPEC.md` section 1. The epoch checkpoints are points on the two-cycle schedule, not separate runs.

**Cross-validation (precision analysis).** With 50 test patients, the interval of a centered-responsiveness contrast between two models is about ±0.15 (pilot). To estimate the same contrasts more precisely, the 400 training patients are split into five folds by their position in the training list. For each fold the prior, the VLM, the detector and the U-Net are trained on the other 320 patients and run on the 80 held out. Validation and test patients are not used. The sealed test set remains the primary analysis; `PRESPEC.md` fixes how the two are worded together.

**Known asymmetries between arms.**
- The VLM is told the view in its prompt and the prior is fitted per view. The detector and the U-Net are not told the view. The detector has four classes (LV, LA, image-left wall, image-right wall).
- The U-Net sees masks, uses a smaller input (288 × 384) and geometric augmentation. Its scale augmentation (0.9–1.1) covers the warp factors, so R_warp is not a primary quantity and R_warp contrasts involving the U-Net are read with that in mind. The detector trains its detection heads, feature pyramid and the upper three ResNet stages (torchvision default); the VLM trains only LoRA weights.
- Passes over the data differ. Each training frame is seen 20 times by the detector and 40 times by the U-Net. The VLM sees it 3 or 6 times per structure query (four queries per frame). This is one reason the main VLM recipe is the longer one.
- The detector is one recipe, not a controlled ablation of the VLM.
- Pseudo-labels in VLM-C come from the same center and vendor as the expert labels.

**Prompt.** One query per structure: the view, a one-sentence anatomical definition, and a request for one box as JSON. The wording is ours and is in `src/fth/prompts.py`; section 8 says how it relates to prior work. The model may decline (`{"present": false}`). The same prompt is used for zero-shot, training and inference.

## 5. Metrics

**Box rules.** Predicted boxes are clipped to the image. If several boxes are returned, the first is used. A missing, declined, unparseable or zero-area box has IoU 0 and counts as a miss; the decline rate and the unparseable rate are reported separately. A U-Net wall construction that fails is a miss. If the reference mask lacks a structure, that frame (and its ED–ES pair) is excluded for that structure and the count is reported.

1. **Localization.** Mean IoU and its difference from the prior; recall at IoU ≥ 0.5 and its difference from the prior. Recall at IoU ≥ 0.75 in tables only.
2. **Center-hit and skill.** Center-hit = predicted box center inside the reference box, reported for LV and LA. Skill = (observed − prior) / (1 − prior), applied to center-hit only, as in [1], and only where the prior is not saturated (LA).
3. **Walls.** Rule of [1]: predicted box center inside the expert myocardial mask, and fraction of predicted box area on the mask, each as a difference from the prior. This rule does not check which wall was found, so IoU with the segment box is added as a stricter number.
4. **Between-frame image responsiveness (Fig. 2b of [1]).** Pearson r between (predicted − prior) and (reference − prior) for box center x, center y, width and height, per structure. Frames with a missing box are excluded and counted.
5. **Within-patient responsiveness, ED→ES (R_sys).** Computed per structure. For patient-view *i* and box edge *e* (normalized coordinates), Δ = edge(ES) − edge(ED). R_sys = Σ Δpred·Δtrue / Σ Δtrue², pooled over the four edges and all patient-views.
   - *Uncentered:* the fraction of the total ED→ES change that the boxes follow.
   - *Centered (primary):* predicted and true Δ are each centered by their own per-view, per-edge mean over the evaluated patients, recomputed within each bootstrap resample. 1 = the boxes follow all of the patient-specific part of the change (how this patient's change differs from the average change); 0 = none of it. A model that always outputs the average systolic change scores 0, as does the prior. The centering removes credit for knowing what systole looks like on average.
   - If either box of a pair is missing, Δpred = 0 and the count is reported. Per-edge values are secondary. Noise in the reference boxes lowers every slope, so a value of 1 is not expected even from a perfect model; the U-Net and detector values are given as practical references.
6. **Controlled-change responsiveness (R_warp).** The same ratio, uncentered, for box(warped) − box(original) under a smooth local 2D warp that enlarges the LV or the LA by a factor of 1.10 about its centroid, with the truth taken from the warped mask. The outline of the ultrasound sector is kept fixed: warped content that falls outside the original sector is blacked out. A factor of 0.90 is a sensitivity check; there the warp pulls a thin black margin into the sector, which cannot be filled. This is an image warp that also stretches speckle, not an anatomical change.
7. **Box-derived contraction (LV).** Box-area change 1 − area(ES)/area(ED) per patient-view: ratio of means to truth and Spearman correlation with truth. Bottom-edge excursion in mm, from the pixel spacing in the image header ("MAPSE-like"): mean absolute error. Patient-level Spearman correlation of box-area change (mean of the two views) with CAMUS EF. These are box-derived proxies, not EF, FAC or MAPSE. Pairs with a missing box are excluded and counted.
8. **Share of the distance covered.** For mean IoU, (arm − prior) / (U-Net − prior). For each responsiveness measure, arm / U-Net, since the prior scores 0. Descriptive; it puts localization and responsiveness on the same footing.
9. Items 5–8 are reported for an arm and structure only if the arm's mean IoU (point estimate, evaluated split) exceeds the prior's for that structure. Otherwise the cell reads "not interpretable".
10. Exploratory breakdowns: by view and by CAMUS `ImageQuality`.

## 6. Analysis

"VLM-A" means seed 0 at the main recipe.

- **Precondition L (localization).** Mean IoU, VLM-A minus prior, for the LV; L holds if the interval is above 0. The same difference is reported for the LA. L is expected to hold and is the condition for interpreting responsiveness, not a finding.
- **Primary endpoints (two).** Both on centered R_sys for the LV, reported as estimates with 95% intervals, and only if L holds. No multiplicity adjustment.
  - P1 (size of the gap): U-Net minus VLM-A.
  - P2 (same labels, different model): detector minus VLM-A. If its interval is above 0, box labels on these images suffice for more responsiveness than the VLM reached. If it includes 0, the test comparison does not show whether they do. It does not identify which difference between the two models is responsible.
- **Named secondary contrasts.** U-Net minus detector (P1 = P2 + this); U-Net minus VLM-A and detector minus VLM-A on LV mean IoU; VLM-A at 6 epochs minus 3 epochs; P1 and P2 on uncentered R_sys and on R_warp; the cross-validated versions; P1 and P2 with the other comparator seeds and with the mean of the three seeds; P1 and P2 for the left atrium; a leave-one-patient-out range of P1 and P2; VLM-A-vt minus VLM-A, U-Net minus VLM-A-vt and detector minus VLM-A-vt; a second seed of the vision-tower recipe if trained; seed 1; label source if run.
- Dose (descriptive only): R_sys against mean IoU for the VLM-A checkpoints, the detector and the U-Net (all six epochs on validation; on the test set only epochs 3 and 6).
- Statistics: patient-level cluster bootstrap, 2,000 resamples, seed 0, percentile 95% intervals, paired resampling for every contrast between models. No p-values; an interval that includes 0 is worded "not separated". The intervals describe the sampling of patients for fixed trained models, not run-to-run training variation. Everything outside L, P1 and P2 is secondary or exploratory.
- Precision: with 50 test patients the intervals are wide. The cross-validation over the 400 training patients gives the same contrasts with narrower intervals; its analysis is in `PRESPEC.md` section 3.
- The test run proceeds only if, on validation, the U-Net reaches R_sys and R_warp ≥ 0.7 and the parse-rate and IoU gates in `PRESPEC.md` pass. This checks that the measure works before it is used.
- The headline sentences for each possible outcome are fixed in `PRESPEC.md` before the test run.

## 7. Outputs

- A short GIF of one test-set heart from ED to ES with the dataset contour (expert at ED and ES; intermediate frames of undocumented provenance), the prior box and the model boxes, with a trace of LV box area per frame. Case rule: the lower median of the per-view uncentered LV ratio Σ Δpred·Δtrue / Σ Δtrue² of VLM-A among the eligible test A4C views (`ImageQuality` Good, half-sequence consistent with the `.cfg` ED and ES indices); details in `PRESPEC.md` section 6. Clip inference is display-only, done in the test session, and used in no metric.
- Main figure: three scatter panels (tuned VLM, detector, U-Net) of true against predicted patient-specific edge change from ED to ES, each with the identity line and the fitted slope (centered R_sys), and one panel showing P1 and P2 with their intervals (test set; cross-validation when complete).
- Second figure: localization (mean IoU, prior as a line) and responsiveness (R_sys and R_warp) for all arms and both training lengths.
- Tables for every metric in section 5, as CSV/JSON of aggregates and predictions.

## 8. Relation to prior work

The EchoLens preprint [1] reports that structure localization "does not emerge from the pretraining of current vision-language models", and that the boxes of off-the-shelf VLMs "did not track image content" (its Fig. 2b, "image responsiveness"). It leaves the fine-tuned case open: "We did not fine-tune vision-language models on our annotations; the comparison shows that structure localization does not arise from pretraining, not that EchoLens would outperform a vision-language model trained for the task." It also notes that its detector can generate grounding labels at scale and names their effect on generated reports as the next question; the optional label-source experiment here tests a smaller precondition of that idea.

The image-responsiveness measure of [1] is a between-frame correlation. We add paired within-patient and controlled changes and report a slope. The measure of [1] is reported for every arm next to ours.

UMind-VL [4] fine-tunes a general ultrasound VLM with LoRA and reports pooled cardiac segmentation (CAMUS among the training sources) and in-house cardiac keypoints. As far as we found, it does not report structure-level boxes against an image-blind control. We make no claim of being first.

**What matches the cited work and what differs.**

| Item | Cited work | Here |
|---|---|---|
| Prior | [1]: per-structure, per-view median reference box, fitted on its internal validation split | Same construction, fitted on the CAMUS training split |
| VLM input | [1]: 640 × 640, zero-padded square | Long side 560, aspect kept |
| Prompt | [1]: view + one-sentence definition + JSON box; text not public (its supplement says it is "provided with the code") | Same structure, our wording |
| Base model, LoRA rank, learning rate, scheduler, warmup, toolkit | EchoAtlas [2]: Qwen2.5-VL-7B, rank 16, 1e-4, cosine, 0.1, LLaMA-Factory | Same (we use the -Instruct checkpoint; the variant is not stated in [2]) |
| Epochs | [2]: 1 | 3 and 6 (two cosine cycles) |
| Batch | [2]: per-device 2 × accumulation 8, four GPUs | 4 × accumulation 4, one GPU |
| Input and task | [2]: 224 × 224 video frames; report and measurement tasks | Single frames, long side 560; box grounding |
| LoRA alpha, target modules, frozen vision tower | not stated in [2] | our choice (alpha 32, all linear layers of the language model; one arm adds the vision tower) |
| Bootstrap | [1]: patient-level cluster bootstrap, 1,000 resamples, seed 0, paired | Same kind; 2,000 resamples, percentile intervals |
| Wall target | [1]: per-wall boxes scored against the CAMUS myocardial mask | Same scoring rule; mid-wall segment boxes of our construction |

Numbers from [1] and [2] are not placed beside ours and no ranking is made. [1] evaluated EchoLens on CAMUS as an external set with a different box convention. It scored the off-the-shelf VLMs on CAMUS against script-generated references of unverified provenance, a comparison it labels "Not interpretable as external validation". Zero-shot numbers against CAMUS mask boxes are not in [1].

## 9. Scope and what is not claimed

- One center, one vendor, apical views, single frames, large structures. Nothing beyond that.
- The tuned VLM is not said to "follow the prior"; the question is how much of a change it follows.
- No claim that localization and responsiveness dissociate. Both are reported on the same footing, as shares of the distance from the image-blind prior to the U-Net.
- No architectural claim: one base model, 560 px input, boxes written as text, LoRA. The vision-tower arm is one ablation, trained with two seeds (`PRESPEC.md` section 1).
- The detector comparison is one recipe. It cannot identify which part of the VLM setup limits responsiveness.
- No claim about EchoLens or EchoAtlas performance.
- Box-derived numbers are proxies, not clinical measurements.

## 10. Data and license

- CAMUS is CC BY-NC-SA 4.0, for non-commercial research, with mandatory citation [3]. This repository contains no dataset files, only a download script.
- Figures and GIFs that contain CAMUS frames carry the source, the license and a note of the changes made (resized, boxes overlaid, locally warped), and are shared under CC BY-NC-SA 4.0.
- Per-frame reference boxes are regenerated from a user's own CAMUS copy by script and are not published. Published tables hold predictions and aggregates.
- LoRA adapter weights are not released.
- No figure or table of [1] or [2] is reproduced.

## References

1. Mahmoudi E, Pecco N, Sheashaa H, et al. Expert-level localization of fine-grained cardiac structures across the transthoracic echocardiogram. medRxiv 2026. doi:10.64898/2026.11.10.26367643. Main text: version 2; supplementary quotes: version 1 supplement.
2. Chao C-J, Asadi M, Li L, et al. EchoAtlas: A Conversational, Multi-View Vision-Language Foundation Model for Echocardiography Interpretation and Clinical Reasoning. medRxiv 2026. doi:10.64898/2026.03.14.26348388.
3. Leclerc S, Smistad E, Pedrosa J, et al. Deep Learning for Segmentation Using an Open Large-Scale Dataset in 2D Echocardiography. IEEE Trans Med Imaging 2019;38(9):2198–2210. doi:10.1109/TMI.2019.2900516.
4. Chen D, Zhao Z, Zhang K, et al. UMind-VL: A Generalist Ultrasound Vision-Language Model for Unified Grounded Perception and Comprehensive Interpretation. arXiv:2511.22256.
5. Bai S, Chen K, Liu X, et al. Qwen2.5-VL Technical Report. arXiv:2502.13923. Model: `Qwen/Qwen2.5-VL-7B-Instruct` (Apache-2.0).
