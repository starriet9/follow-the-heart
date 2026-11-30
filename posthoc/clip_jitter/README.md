# Post hoc: frame-to-frame jitter of the box in the clips

**Status.** Post hoc, and a declared departure from `PRESPEC.md`. Section 6 says: "Clip inference is display-only and used in no metric." This analysis computes a number from that clip inference; the departure is logged in section 8. The number was defined after the clips had been viewed and after the test results were known; no plan was written beforehand. None of the sentences or results of `PRESPEC.md` change.

## What

The clips are the 28 eligible four-chamber test views of section 6. For each clip, every frame between end-diastole and end-systole was answered separately by VLM-A (6 epochs), the vision-tower run, the detector and the U-Net. The dataset's reference boxes are taken from its sequence masks; for the frames between the two test frames those masks are of undocumented provenance.

For each clip and box edge, the edge positions are taken in end-diastole to end-systole order (from the `.cfg` indices, whatever the order in which the sequence is stored), in mm with the clip's pixel spacing. The jitter is

    sqrt(mean(d2^2) / 6)

where d2 are the second differences of the edge position over consecutive frames. For independent noise of SD s around a locally linear movement, d2 has variance 6 s^2, so this estimates s. It uses no reference box: each series is compared only with itself.

Reported: per clip, the bottom edge (the mitral-annulus side) and the mean over the four edges; the mean over clips per model and for the reference boxes; paired contrasts against VLM-A (vision-tower run, detector and U-Net minus VLM-A on the bottom edge; vision-tower run minus VLM-A on the four-edge mean) with 95% intervals from the patient bootstrap of the test analysis (`fth.stats.Bootstrap` over the 50 test patients in split-list order, 2,000 resamples, seed 0; patients without an eligible clip contribute nothing); and the number of clips in which each model is above VLM-A. A clip in which a model has no box in some frame is left out for that model and listed; on the saved clips there is none.

**Clip inference and test-frame inference.** The clips were answered in a separate run from the test frames. At the end-diastolic and end-systolic frames of the 28 clips (56 frames), the clip boxes equal the test-frame boxes for the vision-tower run and the U-Net, and differ in 2 frames for VLM-A and in 9 for the detector (by at most 0.0045 and 0.0028 of the image size; the bottom-edge excursion of a view changes by at most 0.58 and 0.45 mm), in neither of the two views shown in the clips. The source images of the two runs are the same (the dataset's end-diastolic and end-systolic images equal the half-sequence frames at the `.cfg` indices in all 56 frames, and both preparations resize them with the same function to the same size); the prepared images were not kept, and the cause of the differences was not established. The jitter uses the clip predictions only. The reference boxes of the clips come from the dataset's sequence masks, which differ slightly from its end-diastolic and end-systolic masks (the left-ventricle box by up to 1 pixel in 27 of the 56 frames).

## Run

It reads the test session's clip prediction files (`predictions/test/preds/clips_*_test.jsonl`, laid out by `reproduce/rebuild_inputs.py` in `data/reproduce/test/out`) and the CAMUS sequences. It reads the test split, so the caller sets the repository's unseal flag; no model is run:

```
FTH_UNSEAL_TEST=1 .venv/bin/python -I posthoc/clip_jitter/analyze.py [--results-dir data/reproduce/test/out] [--out posthoc/clip_jitter/results]
```

Outputs: `results/clip_jitter.json` and `results/clip_jitter_per_clip.csv` (patient, view, model, number of frames, bottom edge and four-edge mean in mm; no image data). Tests: `.venv/bin/python -I -m pytest posthoc/clip_jitter/tests`; the full run is tested only when the caller has set the flag and the inputs are present.
