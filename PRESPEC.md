# PRESPEC — pre-specification for the single test-set run

**Status: DRAFT, not frozen.** This file becomes binding at the commit that removes this line. That commit is made after the validation gates pass and before any model of this study sees a test patient. Design and definitions are in `SPEC.md`; this file fixes what is analysed, how the result is worded, and what was seen beforehand.

## 1. Frozen items

| Item | Value |
|---|---|
| Data | CAMUS public release, `database_split` lists: training 400 patients, validation 50, testing 50 |
| Test set | "CAMUS test set of 50 patients (`database_split` testing list)", 200 ED/ES frames |
| Targets | LV cavity, LA (primary); two mid-wall segment boxes per frame (secondary). Gate W0 numeric criteria passed on 1,800 training and validation frames: both segments exist in 100%, reference box centre on the myocardial mask in 100% of 3,600 boxes (`results/w0_gate.json`). Human check of overlays (2026-11-25): 20 random overlays and the 5 with the lowest in-box myocardium fraction were viewed by the author, who is not a cardiologist; none was rejected |
| Controlled warp | smooth local warp about the chamber centroid, factor 1.10 (sensitivity 0.90), sector outline kept fixed (`src/fth/warp.py`) |
| Image size | long side 560 px, aspect kept, both sides multiples of 28 |
| Prompt | `src/fth/prompts.py` at commit `[TBD]` |
| Base model | `Qwen/Qwen2.5-VL-7B-Instruct`, revision `[TBD]` |
| LoRA (VLM-A) | rank 16, alpha 32, all linear layers of the language model, vision tower and projector frozen, learning rate 1e-4, cosine, warmup ratio 0.1, batch 4 × accumulation 4, bf16, seed 0, LLaMA-Factory `[TBD version]`. Two stages: 3 epochs (1,200 optimizer steps), then 3 more epochs continued from the stage-1 adapter with a second cosine cycle and the same warmup. The adapter is saved after every epoch |
| Main VLM recipe | 6 epochs (3 + 3). Fallback to 3 epochs if, for seed 0 on validation, the mean IoU pooled over LV and LA at 6 epochs is lower than at 3 epochs by more than 0.01. Decision and inputs: `results/main_recipe.json`, `[TBD]`. The other length is analysed for every VLM run as a named secondary |
| Detector | torchvision Faster R-CNN R50-FPN (COCO weights), input at native 560 px scale, SGD momentum 0.9, learning rate 0.01, weight decay 1e-4, batch 8, 4,000 iterations (500 linear warmup, then cosine decay to 0), torchvision default of three trainable backbone stages, four classes (LV, LA, image-left wall, image-right wall), no flip, no geometric or photometric augmentation, seed 0; top-scoring box per class |
| U-Net | 5 levels, base width 32, input 288 × 384, cross-entropy + Dice, affine (scale 0.9–1.1) and gamma augmentation, AdamW 1e-3 one-cycle, 4,000 steps, batch 16, seed 0. Boxes from the predicted map upsampled to the original size, largest connected component per label |
| Passes over each training frame | VLM-A: 3 or 6 per structure query (four queries per frame); detector: 20; U-Net: 40 |
| Zero-shot | clean frames only; warp frames are run only if its clean mean IoU exceeds the prior's for that chamber. The box coordinate convention is checked on synthetic rectangles before inference (`results/coords_synthetic.json`) |
| Weights | sha256 of every adapter, detector and U-Net checkpoint used in the test run: `[TBD, listed at the freeze]` |
| Cross-validation (precision analysis) | 5 folds over the 400 training patients. Fold k holds out the patients at 0-based position p in `subgroup_training.txt` with p mod 5 = k. Per fold: prior, VLM (both stages), detector (seed 0) and U-Net (seed 0) are trained on the other 320 patients and run on the clean ED and ES frames of the 80 held-out patients. No validation or test patient is used. Folds completed: `[TBD]` |
| Vision-tower arm (VLM-A-vt) | as VLM-A seed 0, with LoRA also on the vision tower; projector frozen. Run only if it fits GPU memory at batch 4 × 4. `[TBD: run or not]` |
| Other runs | VLM-A seed 1 (both stages); detector and U-Net seeds 1 and 2. Label source, if time allows: VLM-B on the first 100 patients of `subgroup_training.txt`; VLM-C on those 100 plus the other 300 labelled by a detector (same recipe) trained on the 100; both with the optimizer steps of VLM-A. Runs actually completed: `[TBD, logged before the test run]` |
| Software | `[TBD: versions]`; analysis code at commit `[TBD]` |

Nothing in this table is changed after the freeze. Every weight used in the test run is trained before the freeze, on training data only. The test run is inference only. Cross-validation folds still running at the freeze may finish afterwards: they never touch validation or test patients, and their analysis is fixed here.

If compute or time runs short, runs are dropped in this order: the label-source arms, the vision-tower arm, VLM-A seed 1, the cross-validation. Detector and U-Net extra seeds are dropped first if they would delay a VLM run. VLM-A seed 0 at both lengths and the seed-0 detector and U-Net are never dropped. The cross-validation is analysed only if all five folds complete; otherwise it is reported as pending. What was dropped is logged before the test run.

## 2. Endpoints

"VLM-A" below means VLM-A seed 0 at the main recipe of section 1.

**Precondition L (localization).** Mean IoU, VLM-A minus prior, for the LV on the 200 test frames. L holds if the 95% interval is above 0. The same difference is reported for the LA. L is expected to hold. It is the condition under which responsiveness can be interpreted, not a finding of this study.

**Primary (two).** Both are contrasts of within-patient responsiveness R_sys (centred, four edges pooled) for the LV, each reported as an estimate with its 95% interval. Both are reported only if L holds; otherwise outcome D applies. No multiplicity adjustment is made for the two.

- **P1 (size of the gap).** U-Net (seed 0) minus VLM-A.
- **P2 (same labels, different model).** Detector (seed 0) minus VLM-A. Both are trained on the same images and boxes. Interval above 0: box labels on these images suffice for more responsiveness than VLM-A reached, so at least that part of the gap to the U-Net is not attributable to box rather than mask supervision. Interval includes 0: the comparison leaves open what limits VLM-A. In neither case does it identify which difference between the two models (architecture, pretraining, trainable weights, passes over the data, output format) is responsible.

**Named secondary contrasts.**

- U-Net minus detector on the same quantity (P1 = P2 + this contrast).
- U-Net minus VLM-A and detector minus VLM-A on LV mean IoU, shown beside P1 and P2 so that responsiveness is read next to accuracy.
- Training length: VLM-A at 6 epochs minus VLM-A at 3 epochs, on centred R_sys and on mean IoU; P1 and P2 at the other length.
- P1 and P2 on uncentred R_sys and on R_warp.
- Cross-validated P1, P2, U-Net minus detector and the training-length contrast (section 3).
- VLM-A-vt minus VLM-A, if run.
- VLM-A seed 1, if run: P1 and P2 with the seed-1 VLM against the seed-0 comparators and against the seed-1 comparators. Each is reported.
- Label source, if run: VLM-C minus VLM-B and VLM-A minus VLM-C, on mean IoU and R_sys.

**Other secondary.** All other quantities in `SPEC.md` section 5 for all arms, including the share of the prior-to-U-Net distance covered; the VLM-A epoch checkpoints.

**Exploratory.** Breakdowns by view and by `ImageQuality`.

## 3. Statistics and rules

- Patient-level cluster bootstrap, 2,000 resamples, seed 0, percentile 95% intervals. Every contrast between two models resamples the same patients for both. For R_sys the per-view centring is recomputed inside each resample.
- No p-values. "Above 0" means the 95% interval excludes 0 on the positive side. An interval that includes 0 is worded "not separated", never as equivalence.
- The intervals describe the sampling of patients for fixed trained models. They do not include run-to-run training variation; seed 1 and the five fold models show some of it.
- Predicted boxes are clipped to the image; the first box is used if several are returned. Missing, declined, unparseable or zero-area box: IoU 0, miss, Δpred = 0 in responsiveness; excluded (and counted) in the between-frame correlation and the box-derived contraction numbers. Counts are reported per arm.
- If the reference mask lacks a structure, that frame and its ED–ES pair are excluded for that structure and the count is reported.
- Responsiveness and box-derived contraction are reported for an arm and structure only if the arm's test mean IoU (point estimate) exceeds the prior's for that structure. Otherwise the cell reads "not interpretable".
- The test inference is run once per arm. No arm, prompt, checkpoint or metric is changed after seeing test results. Any later analysis is labelled post hoc.
- On opening the test set, the number of frames with an LA mask is counted and compared with the 197 reported in [1] (99 A2C, 98 A4C). This is information about whether the 50 patients are the same; it changes nothing in the analysis.

**Cross-validation analysis.** The out-of-fold predictions of the five folds are pooled (400 patients). Mean IoU differences use each fold's own prior. For centred R_sys, predicted and true Δ are centred per fold × view × edge, and numerator and denominator are summed over folds. The bootstrap resamples patients within each fold (2,000 resamples, seed 0, paired for contrasts) and recomputes the centring. The interval treats the five fold models as fixed and ignores that their training sets overlap. The five per-fold estimates are shown. Fold models are trained on 320 patients, not 400.

**How the test set and the cross-validation are worded together**, for P1 and P2 separately:

1. Test interval excludes 0: the test result is stated, with the cross-validated estimate and interval beside it.
2. Test interval includes 0 and the cross-validated interval excludes 0: "not separated in the 50-patient test ([d], 95% interval [lo, hi]); across 400 cross-validated training patients the [detector / U-Net] followed [more / less] ([d], [lo, hi])".
3. Both include 0: "not separated; the cross-validated difference lies within [lo, hi]".
4. If the folds are not complete at publication, only the test result is given and the text says that the cross-validation is pending.

## 4. Validation gates (before the freeze)

| Gate | Threshold |
|---|---|
| W0 walls (CPU) | both segments exist in ≥ 98% of frames; reference box centre inside the mask for ≥ 95% of boxes; human check of 20 overlays |
| Tuned VLM parse rate | ≥ 98% of validation queries give a box (main recipe) |
| U-Net | mean box IoU over LV and LA ≥ 0.80 |
| Detector | mean box IoU over LV and LA ≥ 0.75 |
| Measure works | U-Net R_sys (centred, LV) ≥ 0.7 and R_warp (LV) ≥ 0.7 |

A failed gate stops the run for a written decision recorded in section 8. It does not license a silent change. The only setting chosen on validation is the VLM training length, by the rule in section 1. That rule uses mean IoU only; validation R_sys at both lengths is visible when it is applied.

## 5. Headline wording, fixed in advance

Numbers in brackets are filled from the test run. The words are not changed.

**If L holds.** The headline states the measured numbers. The P1 and P2 sentences are chosen by their intervals.

| Part | Text |
|---|---|
| Headline | "On CAMUS, a LoRA-tuned Qwen2.5-VL-7B localizes the left ventricle (mean IoU [x]; image-blind box [x]; U-Net [x]). Between end-diastole and end-systole its boxes follow [uncentred R_sys] of the change and [centred R_sys] of the patient-specific part of it (U-Net [x] and [x])." |
| P1, interval above 0 | "The gap to the U-Net on the patient-specific part is [d] (95% interval [lo, hi])." |
| P1, interval includes 0 | "On the patient-specific part the VLM and the U-Net are not separated (difference [d], 95% interval [lo, hi])." |
| P1, interval below 0 | "On the patient-specific part the VLM's boxes followed more than the U-Net's (difference [d], 95% interval [lo, hi])." |
| P2, interval above 0 | "A detector trained on the same boxes follows [x] (difference from the VLM [d], 95% interval [lo, hi]): the box labels were sufficient for more than the VLM reached." |
| P2, interval includes 0 | "A detector trained on the same boxes follows [x]. It is not separated from the VLM (difference [d], 95% interval [lo, hi]), which leaves open what limits the VLM." |
| P2, interval below 0 | "A detector trained on the same boxes follows [x], less than the VLM (difference [d], 95% interval [lo, hi])." |
| Training length (always) | "At [the other length] epochs the same model follows [x] of the patient-specific part (mean IoU [x]); the difference between 6 and 3 epochs is [d] (95% interval [lo, hi])." |

Next to the P2 sentence the text gives both models' LV mean IoU and says that this is one detector recipe, not a controlled ablation.

**If L does not hold (outcome D).** "LoRA at this scale did not beat the image-blind box on CAMUS for the left ventricle (difference [d], 95% interval [lo, hi])", with the failure analysis. Responsiveness is reported only where the rule in section 3 allows.

Clauses added by fixed rules:

- **Cross-validation.** By the rule in section 3.
- **Consequence.** If the ratio of means of box-area change (VLM-A over truth) has a 95% interval below 1: "The contraction implied by its boxes is [ratio] of the true box-area change." Otherwise omitted.
- **Second seed (if run).** "With a second training seed the VLM follows [x]; P1 [d], P2 [d]." The numbers are given as measured.
- **Vision tower (if run).** VLM-A-vt minus VLM-A on centred R_sys above 0: "Training the vision tower as well raised this to [x] (difference [d], 95% interval [lo, hi])." Interval includes 0: "Training the vision tower as well gave [x], not separated from the main recipe (difference [d], 95% interval [lo, hi])." Below 0: stated as measured.
- **Label source (if run).** VLM-C minus VLM-B above 0 on mean IoU, and the interval of VLM-A minus VLM-C inside ±0.02 mean IoU: "For localization, detector-generated boxes taught the VLM as well as expert-derived boxes to within 0.02 mean IoU." Otherwise the differences are reported as measured, without that sentence.

Words not used in any outcome: "follows the prior", "first", "not yet", "teaches", "significant" or "no difference" for an interval that includes 0, EF / FAC / MAPSE without "box-derived" or "-like", and any comparison with numbers from [1] or [2].

## 6. GIF case rule

Among test A4C views whose `ImageQuality` is Good, the view whose VLM-A uncentred LV ratio, Σ over edges of Δpred·Δtrue / Σ over edges of Δtrue², is the median. With an even count, the lower of the two middle cases. The caption says "median case". Direction from the `.cfg` ED and ES indices; a clip whose indices disagree with its ED and ES files is not eligible. Clip inference is display-only and used in no metric. It is run in the test session on every eligible clip, so that the case can be picked by this rule without a second session. The contour shown is the dataset's (expert at ED and ES; intermediate frames of undocumented provenance).

## 7. What was seen before the freeze

**Validation pilot (2026-11-20).** One feasibility run on the training and validation data shaped this design: zero-shot, LoRA at 1 and 3 epochs (three structures, warmup 0.03), and a U-Net. The training server never received test patients. Validation numbers from that pilot (50 patients, 200 frames):

| Model | LV mean IoU | LA mean IoU | LV R_sys centred | LV R_sys uncentred | LV R_warp |
|---|---|---|---|---|---|
| Prior | 0.562 | 0.408 | 0 | 0 | 0 |
| Zero-shot | 0.135 | 0.067 | not interpretable | not interpretable | not interpretable |
| LoRA 1 epoch | 0.741 | 0.629 | 0.30 | 0.44 | 0.46 |
| LoRA 3 epochs | 0.802 | 0.711 | 0.50 | 0.72 | 0.69 |
| U-Net | 0.894 | 0.854 | 0.81 | 0.96 | 0.96 |

These values were recomputed from the pilot's stored predictions with the analysis code of this repository (`results/pilot_validation/`). They equal the pilot's own figures except for the zero-shot row: the pilot did not clip predicted boxes to the image (0.129 and 0.064 unclipped). In the pilot the coordinate convention was checked on synthetic rectangles (model-input pixel coordinates gave a median IoU of 0.95; normalised conventions gave 0), and 913 of its 1,000 zero-shot answers on CAMUS were boxes covering essentially the whole image.

Measured as the share of the distance from the prior to the U-Net, the 3-epoch pilot model had covered 72% on LV mean IoU, 62% on centred R_sys, 75% on uncentred R_sys and 72% on R_warp. The pilot therefore does not show localization running ahead of responsiveness, and no wording in section 5 says so.

The wall targets, the detector arm, the label-source arms, the paired contrasts and the wording table were added after this pilot. The warp was also changed after it: the pilot's warp displaced the sector outline near the chamber; the version used here keeps the outline fixed.

**Design changes on 2026-11-26, before any model of this study was trained.**

1. Endpoints. Localization against the prior was a primary endpoint and is now precondition L. The detector contrast was the key secondary and is now P2. L and P1 were chosen with the pilot numbers known. No detector had been trained, in this study or in the pilot, when P2 was fixed. The draft was committed locally at `[TBD commit]` before any detector training.
2. Training length. The main VLM recipe was 3 epochs and is now 6 (3 + 3) with the fallback rule of section 1. Reasons: in the pilot, responsiveness was still rising from 1 to 3 epochs, and the comparators see each frame 20 and 40 times.
3. The cross-validation and the vision-tower arm were added. VLM-A seed 2 was removed. The label-source arms became optional.
4. The headline wording was rewritten to state measured numbers (see the paragraph on shares above).

**Contact with test patients before the freeze.** No model, box, prior or metric of this study has been computed on a test patient. For completeness:

1. File integrity: the test patients' files were checked for existence, readability and matching image/mask shapes.
2. An earlier feasibility check for a different design, since abandoned, processed all 500 patients: it rendered frames, placed occlusion masks, tabulated EF categories and image-quality counts including for the 50 test patients, and ran a public EF regression model (EchoNet-Dynamic) on the test patients' A4C clips. None of this involved the models or measures of this study.
3. While checking how the public split relates to the original challenge split, image-quality and EF counts were computed once over patients 0001–0450 as a whole (the test list lies inside that range). No statistic of the test list alone was computed or kept, and the counts were not used for any decision.

**Validation results of this study's arms (session 1).** `[TBD: table, main-recipe decision and gate outcomes, filled before the freeze]`

**Cross-validation results seen before the freeze.** `[TBD: none, or the folds and numbers that were visible]`

## 8. Deviations log

Entries are appended with date, what changed, why, and whether test results were known. `[empty]`

## References

[1] EchoLens preprint, medRxiv 2026, doi:10.64898/2026.11.10.26367643. [2] EchoAtlas preprint, medRxiv 2026, doi:10.64898/2026.03.14.26348388. Full list in `SPEC.md`.
