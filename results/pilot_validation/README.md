# Validation pilot, re-analyzed with this repository's analysis code

**These are validation-split pilot numbers, not results of this study.** They come from one
feasibility run that preceded `SPEC.md` (see `PRESPEC.md` section 7): zero-shot
Qwen2.5-VL-7B-Instruct, one LoRA run read at 1 and 3 epochs (three structures: LV cavity, LV
myocardium, LA; warmup ratio 0.03, not the 0.1 fixed for this study), and a U-Net. The pilot had
no wall-segment queries and no detector. The CAMUS validation split (50 patients, 200 ED/ES
frames) was used; no test patient was involved.

The purpose of this folder is to check `scripts/analyze.py` against the pilot's own analysis.
The pilot prediction files are not distributed; they were converted to the prediction-file
contract with `scripts/convert_pilot_preds.py` and analyzed with

```
python -I scripts/analyze.py --split val --index data/derived/index_trainval.json \
    --prior results/prior_train.json --warp-truth <converted>/warp_truth.json \
    --arm zeroshot=<converted>/zeroshot.jsonl --arm lora_1ep=<converted>/lora_1ep.jsonl \
    --arm lora_3ep=<converted>/lora_3ep.jsonl --arm unet=<converted>/unet.jsonl \
    --contrast unet-lora_3ep --contrast unet-lora_1ep --contrast lora_3ep-lora_1ep \
    --gif-arm lora_3ep --expected-rows covered --out results/pilot_validation
```

Arm names: `zeroshot`, `lora_1ep`, `lora_3ep` (pilot LoRA after 1 and 3 epochs), `unet`;
`prior` is the image-blind prior fitted on the training split, `prior_ref` the same construction
fitted on the evaluated frames (reference only). `myo` (whole-myocardium box) is a pilot-only
structure. Only the x1.10 warp was run in the pilot, so there are no x0.90 rows.

Differences from the pilot's own tables:
- Predicted boxes are clipped to the image (SPEC section 5). The pilot did not clip. This changes
  only the zero-shot arm, whose boxes often extended beyond the image (565 of 600 clean boxes):
  mean IoU LV 0.135 / myocardium 0.276 / LA 0.067 here, against 0.129 / 0.263 / 0.064 unclipped.
  Without clipping this code reproduces the pilot's zero-shot values.
- LA reference boxes come from the CAMUS masks in both analyses; LA numbers here supersede any
  approximate LA values computed from reconstructed boxes.
- Every tuned and U-Net query returned a box (parse rate 100%), so the rule "missing box gives
  Δpred = 0" and the pilot's rule "drop the pair" give the same numbers.
- Intervals use a different random stream from the pilot's (one shared resample matrix, seed 0),
  so they differ from the pilot's by up to about 0.015.

Zero-shot responsiveness and box-derived contraction read "not interpretable" because its mean
IoU is below the prior's (SPEC section 5.9).

Files: `metrics.json` (everything), `localization.csv`, `responsiveness.csv`, `fig2b.csv`,
`walls.csv` (prior only, since the pilot had no wall queries), `contraction.csv`,
`contrasts.csv`, `breakdowns.csv`, `summary.md`, `share_of_prior_to_unet.csv` (empty: the
pilot has none of this study's arms). Aggregates only. `--expected-rows covered` checks each
file for completeness against the conditions it covers, since the pilot's query design (no wall
segments, x1.10 warp only) differs from this study's.

Data: CAMUS (Leclerc et al., IEEE TMI 2019), CC BY-NC-SA 4.0.
