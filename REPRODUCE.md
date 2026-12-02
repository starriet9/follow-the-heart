# Reproduce

Run from the repository root. This repository holds the code, the result files and the saved predictions of every model (`predictions/`; what each file holds is in `predictions/README.md`). Two inputs are not in it:

- **A CAMUS copy** in `data/camus`, fetched from the dataset's source by `scripts/download_camus.py`. Every analysis and figure command below needs it.
- **A GPU** for training and inference (`scripts/pipeline/`, steps and order in its README). The commands below run no model and need no GPU.

**Without the dataset** these checks run on the repository alone: the tests at the end of this page (those that need CAMUS are skipped and say so), among them the checks that tie the numbers of the README and of the project page to the result files; the freeze check, `bash scripts/pipeline/freeze_check.sh`, in a git clone; and the checksums, `cd predictions && sha256sum -c SHA256SUMS` for every file of that folder and the test session's own list as given below. Any number that needs the reference boxes (IoU, the shares followed, the errors in mm) can be recomputed only with CAMUS.

Environment (CPython 3.12; exact versions in `requirements.txt`):

```
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch==2.15.0+cpu torchvision==0.29.2+cpu
uv pip install --python .venv/bin/python -r requirements.txt && uv pip install --python .venv/bin/python -e .
```

Data (training and validation patients; the test patients separately, for the single test run):

```
.venv/bin/python -I scripts/download_camus.py
.venv/bin/python -I scripts/download_camus.py --include-test --patient-splits test
```

Analyses. The code refuses to read the test split unless `FTH_UNSEAL_TEST=1` is set.

The test analysis (`scripts/pipeline/50_analyze_test.sh`) needs a git clone of this repository: it first runs `scripts/pipeline/freeze_check.sh`, which compares the code with the freeze commit named in `PRESPEC.frozen` (`3867a62`). It also needs the test session's record of the end of inference, `predictions/test/INFERENCE_ENDED`, which `reproduce/rebuild_inputs.py` copies into place. Without that record, the first run with `--inference-ended` writes it (the arms found count as the arms run) and exits without analyzing. The next run, without the flag, analyzes.

```
# the inputs, from CAMUS and predictions/ (no model is run): the reference boxes of the training, validation and
# test frames and the warp truth, rebuilt from the CAMUS masks, and the test session's folder layout
# -> data/derived/index_trainval.json, data/reproduce/ (both git-ignored)
FTH_UNSEAL_TEST=1 .venv/bin/python -I reproduce/rebuild_inputs.py
# the pre-specified test analysis -> results/test (metrics.json, wording.md, tables)
FTH_UNSEAL_TEST=1 FTH_RUN_S2_ROOT=data/reproduce bash scripts/pipeline/50_analyze_test.sh data/reproduce/test/out results/test
# the pre-specified 5-fold cross-validation -> results/cv
.venv/bin/python -I scripts/analyze_cv.py --preds 'predictions/cv/fold{k}/preds' --folds predictions/cv/folds.json \
    --prior 'predictions/cv/prior_fold{k}.json' --out results/cv
# post hoc: cross-validation of the vision-tower recipe -> posthoc/vt_cv/results (reads predictions/cv)
.venv/bin/python -I posthoc/vt_cv/analyze_vt_cv.py --out posthoc/vt_cv/results
# post hoc: paired contrasts of the box-derived quantities -> posthoc/contraction_contrasts/results
FTH_UNSEAL_TEST=1 .venv/bin/python -I posthoc/contraction_contrasts/analyze.py --out posthoc/contraction_contrasts/results
# post hoc: the average-change baseline -> posthoc/contraction_contrasts/results/average_change_baseline.*
# (reads the training frame index data/derived/index_trainval.json rebuilt above)
FTH_UNSEAL_TEST=1 .venv/bin/python -I posthoc/contraction_contrasts/average_change_baseline.py --out posthoc/contraction_contrasts/results
# post hoc: bias and limits of agreement of the bottom-edge rise -> posthoc/agreement/results
# (reads the constants of the average-change baseline above)
FTH_UNSEAL_TEST=1 .venv/bin/python -I posthoc/agreement/analyze.py --out posthoc/agreement/results
# post hoc: frame-to-frame jitter of the clip predictions -> posthoc/clip_jitter/results
FTH_UNSEAL_TEST=1 .venv/bin/python -I posthoc/clip_jitter/analyze.py --out posthoc/clip_jitter/results
```

Rerun from the same prediction files, the seven analyses reproduce the committed result files; the only differences are the runtime recorded in `results/test/metrics.json` and the input paths recorded in `posthoc/vt_cv/results/metrics_vt_cv.json`.

The records of the test session are in `predictions/test/` (`logs/`, `timings.tsv`, `STATUS`, `preflight.json`, `versions.txt`, ...). The session's checksum list verifies them in place: `cd predictions/test && sha256sum -c --ignore-missing SHA256SUMS`; the three files of `derived/` are not shipped and are checked by `reproduce/rebuild_inputs.py` after it rebuilds them.

Figures. These read the result files (including those of `posthoc/agreement` and `posthoc/clip_jitter`), the prediction files and the CAMUS frames:

```
FTH_UNSEAL_TEST=1 .venv/bin/python -I scripts/make_figures.py all_patients --out figures/all_patients.png
# the clips of the page and the README, without the title line (add --title to draw it)
FTH_UNSEAL_TEST=1 .venv/bin/python -I scripts/make_gif.py --two-recipes lowest   # figures/clip_two_recipes.gif, .png, cases.json
FTH_UNSEAL_TEST=1 .venv/bin/python -I scripts/make_gif.py --two-recipes median   # figures/clip_median_case.gif, .png
# the top clip laid out for e-mail (600 px wide, with the title) and its end state at twice the size
FTH_UNSEAL_TEST=1 .venv/bin/python -I scripts/make_gif.py --two-recipes lowest --mail   # figures/clip_mail.gif, .png
```

The figure and clip code computes no number of the tables. With the functions of the frozen analysis it computes per-view values that no result file stores: the ratio of the lowest-ratio view in `figures/cases.json`; the bottom-edge excursion of each test view (the dots and the rings of the agreement panels); and, for the two views of the clips, the share of the change followed, the IoU of the end-systolic test frame and the bottom-edge excursions whose difference is the gap at the end of the graph. The figure code checks that each panel's mean absolute error equals the analysis value, that the bias, SD and limits of agreement of the plotted points equal those of `posthoc/agreement` (to 1e-9; likewise for the average-rise baseline and the image-blind box), and that the conditions stated by its two reading lines hold (test set and cross-validation on the patient-specific part). The clip code checks that the first and last frames of a clip give the excursions of the analysis (within 0.002 mm), that the gap at the end of the graph is the difference of those excursions, that the share followed by the main recipe equals `figures/cases.json`, that the jitter printed for the shown clip equals its row in `posthoc/clip_jitter/results/clip_jitter_per_clip.csv`, and that the median case equals `gif_case` in `results/test/metrics.json`. The committed figures are rendered with the font Lato; without Lato the scripts use DejaVu Sans and print a warning.

Tests (those that need CAMUS are skipped without it; those that read the test split run only when the caller has set `FTH_UNSEAL_TEST=1`):

```
.venv/bin/python -I -m pytest -q tests posthoc/vt_cv/tests posthoc/contraction_contrasts/tests posthoc/agreement/tests posthoc/clip_jitter/tests
# with CAMUS downloaded: the same tests including those that read the test split (among them a recomputation of the
# test analysis and of both cross-validations from CAMUS and predictions/, compared with the committed files)
FTH_UNSEAL_TEST=1 .venv/bin/python -I -m pytest -q tests posthoc/vt_cv/tests posthoc/contraction_contrasts/tests posthoc/agreement/tests posthoc/clip_jitter/tests
```

