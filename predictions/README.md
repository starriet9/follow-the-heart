# Predictions

The saved box predictions of the test run and of the cross-validations of this study. With them and a CAMUS download, every number in `results/` and `posthoc/*/results/`, the figure and the clips can be recomputed without a GPU and without running any model (`REPRODUCE.md`). No image and no mask is included.

| Files | Content |
|---|---|
| `test/preds/<arm>_test.jsonl` | The test session's predictions for the 200 test frames, one JSON object per line: `qid`, `pid`, `view`, `phase` (ED, ES), `struct` (lv, la, wall_l, wall_r), `cond` (clean, or a 10% warp of the LV or LA: warp_lv_110, warp_lv_090, warp_la_110, warp_la_090), `status` (box, declined, unparseable, ...), `box_norm` (x1, y1, x2, y2 as fractions of the image width and height) and, for the VLMs, `raw` (the model's text answer). |
| `test/preds/clips_<arm>_test.jsonl` | The clip predictions: every frame of the 28 eligible clips of `PRESPEC.md` section 6 (`cond` clip; `phase` fNN = the stored frame index of the half-sequence). |
| `test/preds/*.jsonl.source.json` | The model revision and the SHA-256 of the LoRA adapter that wrote the file; every adapter checksum is listed in `weights.sha256`. |
| `test/preds_test.sha256`, `test/SHA256SUMS`, `test/markers.txt`, `test/INFERENCE_ENDED` | The test session's checksum lists, stage markers and end-of-inference record, unchanged. `SHA256SUMS` lists every output of the session; all of them are here except the three files of `derived/` (reference boxes and dataset metadata, rebuilt from CAMUS), whose listed checksums let the rebuilt files be checked. |

The test session's own records, unchanged (in the session's folder layout, so that `test/SHA256SUMS` verifies them in place). They are what the session wrote about itself, not independent proof of how it ran:

| Files | Content |
|---|---|
| `test/logs/pipeline.log`, `test/timings.tsv` | Start and end of every stage in UTC (the log) and as Unix times with durations and exit codes (the table). |
| `test/logs/<stage>.log`, `test/STATUS` | The output of each stage (checksum checks of the weights, query counts, progress, answer counts) and the final status line of the session. |
| `test/logs/weights_verified.log`, `test/weights.sha256` | The check of every weight file against `weights.sha256` before inference (35 entries, the file of the freeze commit). |
| `test/preflight.json`, `test/preflight/` | The pre-flight check of `PRESPEC.md` section 3 on 25 validation patients: its result, the validation queries, the four arms' validation predictions with their checksums, the checksums of the validation files used. |
| `test/versions.txt`, `test/pip_freeze.txt`, `test/model_revision.txt` | GPU, drivers and package versions of the test machine; the revision of the base model. |
| `test/configs/*.yaml` | The training configurations of the VLM runs, as copied onto the test machine. |
| `test/camus_test_sha256.txt` | Checksums of the CAMUS test files the session downloaded. |
| `test/prep_report_test.json`, `test/la_count_test.json`, `test/zeroshot_warp_decision_test.json` | Counts of the test preparation, the left-atrium frame count of section 3, and the zero-shot warp rule of section 1 as applied during inference. |
| `test/preds/*.timing.json`, `test/preds/*_summary.json` | Run times, batch size, memory and the adapter used (as a path on the test machine) of each VLM inference; row counts of each U-Net inference. |
| `cv/fold<k>/preds/{vlm_ep3,vlm_ep6,detector,unet}.jsonl` | The out-of-fold predictions of the pre-specified 5-fold cross-validation (the 80 held-out training patients of each fold, clean end-diastolic and end-systolic frames). |
| `cv/fold<k>/preds/vlm_vt_ep{3,6}.jsonl` (+ `.source.json`) | The same for the post hoc cross-validation of the vision-tower recipe. These fold models were trained after the test run, so their adapter checksums are not in `weights.sha256`. |
| `cv/fold<k>/gpu_vt.txt` | The GPU type on which the fold's vision-tower model was trained (read by `posthoc/vt_cv`). |
| `cv/folds.json`, `cv/prior_fold<k>.json` | The fold assignment of the 400 training patients, and the image-blind box of each fold (median boxes of its training patients). |
| `SHA256SUMS` | Checksums of every file in this folder. |

The test prediction files match the checksum list the test session wrote (`test/preds_test.sha256`); that list is a record of the session, not independent proof. The cross-validation files are copies of the fold outputs; no checksum list of those sessions is published. Not included: the trained weights, which are not released (their checksums are in `weights.sha256`, committed with the freeze commit `3867a62` before the test run); images, masks and the per-frame reference boxes, which `reproduce/rebuild_inputs.py` rebuilds from the CAMUS masks; and the timing and summary files of the cross-validation runs (run times and paths of the training machines; no analysis reads them).

License: the predictions are derived from the CAMUS dataset and are shared under CC BY-NC-SA 4.0, like the dataset. Cite: Leclerc S, Smistad E, Pedrosa J, et al. Deep Learning for Segmentation Using an Open Large-Scale Dataset in 2D Echocardiography. IEEE Trans Med Imaging 2019;38(9):2198–2210. doi:10.1109/TMI.2019.2900516.

A note on two equal counts: without fine-tuning the model returned 106 boxes over the 800 clean queries of the test set (94 for the left ventricle, 6 for each wall, none for the left atrium) and declined 694. It therefore declined 106 of the 200 left-ventricle queries, the count the top-level README gives. The two 106s are different counts.
