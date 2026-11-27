# Session-1 pipeline (training and validation on one GPU machine)

Stage scripts that run on any Linux machine with an NVIDIA GPU, Python 3 with a CUDA build of
PyTorch, and this repository checked out. They contain no provider-specific code. Everything is
run from the repository root. The CAMUS test split is never downloaded or opened here.

## Session 1 (training and validation; cross-validation folds)

```
bash scripts/pipeline/run_session1.sh --deadline <epoch seconds> [--items pod1,fold:0,vt,seed1,b,c,specialists]
DRY_RUN=1 [GPU_MEM_GB=32] [S_PER_STEP=6.1] bash scripts/pipeline/run_session1.sh [...]   # plan only
```

Items (one machine runs one or more):

| Item | What it runs |
|---|---|
| `pod1` | Smoke runs of the main recipe and the vision-tower arm (s/step, peak GPU memory, LoRA targets). Coordinate check (`coords_check.py`). VLM-A seed 0 stage 1 (epochs 1–3), validation inference of epochs 1–3, zero-shot. Stage 2 (epochs 4–6) and its inference. Main-recipe rule (`choose_main_recipe.py`). Validation analysis and gates. U-Net and detector seeds 0–2. |
| `fold:K` | Cross-validation fold K: prior, VLM (3 + 3), detector and U-Net on the 320 training-fold patients; held-out inference at epochs 3 and 6. Outputs go to `run/out/folds/foldK/`. |
| `vt`, `seed1`, `b`, `c` | Vision-tower arm, VLM-A seed 1, VLM-B, VLM-C (with the labeling detector and pseudo-labels first). Each runs 3 + 3 epochs with validation inference at epochs 3 and 6. |
| `specialists` | Detector and U-Net seeds `$SPECIALIST_SEEDS` (default `1 2`). |

**GPU memory decides the schedule.**
- At 40 GB or more, the specialists run in the background during VLM stage 1.
- Below 40 GB nothing shares the GPU with VLM training. The order is: coordinate check and zero-shot, then U-Nets and detectors, then each VLM stage alone.
- In that sequential order, a specialist that would leave too little time for the VLM run is deferred, together with all later ones, to the `specialists` item.

**Smoke guard.** It is optional and set by `FTH_MAX_S_PER_STEP` / `FTH_MAX_PEAK_GB`. If the main-recipe smoke run exceeds either limit, the pipeline stops before the long run and writes a one-line verdict to `run/STATUS`.

`run/STATUS` always holds the current stage in one line.

**Run table.** `lf_runs.py` is the single table of LoRA runs. `make_lf_configs.py` writes `configs/lf/*.yaml` from it, and `check_lf_config.py` checks them.

**Stages and checkpoints.**
- Every run has two stages:
  - `<run>` covers epochs 1–3;
  - `<run>_s2` covers epochs 4–6, continuing the stage-1 final adapter with a fresh optimizer and a second cosine cycle.
- There is one adapter per epoch: steps 400/800/1200 per stage, or 320/640/960 for the folds.
- VLM-B and VLM-C use the same optimizer steps as VLM-A.
- Arm names carry the length: `vlm_a_ep1`..`vlm_a_ep6` (seed 0), `vlm_a_seed1_ep3`/`_ep6`, `vlm_a_vt_ep3`/`_ep6`, `vlm_b_ep*`, `vlm_c_ep*`.

**Main recipe.** It is 6 epochs, unless the validation mean IoU pooled over LV and LA at epoch 6 is lower than at epoch 3 by more than 0.01. `results/main_recipe.json` records the decision; `analyze.py` and `check_gates.py` read it.

**Contrasts.**
- P1 = U-Net − VLM-A(main); P2 = detector − VLM-A(main).
- U-Net − detector; VLM-A ep6 − ep3; vision tower − VLM-A.
- Seed-1 versions of P1 and P2, against both the seed-0 and the seed-1 specialists.
- The other length.
- The share of the prior-to-U-Net distance (descriptive).

**Cross-validation analysis.** `scripts/analyze_cv.py` runs on the pooled out-of-fold predictions. The bootstrap is stratified by fold, and centering is per fold × view × edge.

**Projected durations.**
- The step time comes from the smoke run (`run/s_per_step.txt`). Before that it is `$S_PER_STEP`, or 6.99 s per step (pilot, A40).
- Any estimate can be overridden with `EST_<name>`.

## Stages

Every stage is idempotent.
- `run/markers/<stage>.done` makes a re-run skip it; a failed stage leaves `<stage>.failed`.
- Each stage appends to `run/timings.tsv`.
- Logs go to `run/logs/<stage>.log`.

| Script | What it does |
|---|---|
| `00_setup.sh` | venv over the system CUDA torch; pinned `requirements-gpu.txt`; versions recorded. |
| `04_model.sh` | Downloads the base model at the pinned revision. |
| `01_data.sh` | CAMUS training and validation patients only; sha256 manifest. |
| `02_prep.sh` | Index, prior (must equal `results/prior_train.json`), prepared data, content hashes. |
| `03_smoke.sh` | Smoke runs `smoke` and `smoke_vt`; smoke guard. |
| `05_coords.sh` | Synthetic coordinate-convention check of the base model. |
| `06_folds.sh` | Cross-validation folds (`prep_folds.py`). |
| `10_zeroshot.sh` | Zero-shot on the clean validation queries. |
| `11_unet.sh SEED [--fold K]`, `12_detector.sh SEED [--fold K]` | Specialists. |
| `13_pseudolabels.sh` | VLM-C training set. |
| `14_choose_main.sh` | Main-recipe rule. |
| `15_analyze_val_pod.sh` | Validation analysis and gates on the GPU machine. |
| `20_train_vlm.sh CONFIG` | One LoRA stage through `lf_train.py`, which also records peak GPU memory. |
| `21_infer_vlm.sh RUN EPOCH` | Inference of one epoch's adapter. |
| `30_collect.sh` | Incremental collection into `run/out` and `run/weights`. |

## Session 2: the single test-set run (after the freeze)

The guard is `require_unsealed` in `lib.sh`. Every test stage refuses to run unless:
- the operator set `FTH_UNSEAL_TEST=1` explicitly;
- `PRESPEC.frozen` holds the freeze commit hash;
- `PRESPEC.md` is no longer a draft.

The weights are checked against `weights.sha256`, which `freeze_weights_manifest.sh` writes at
the freeze. All weights are checked first, and each weight set is checked again right before
it is used.

```
FTH_UNSEAL_TEST=1 bash scripts/pipeline/run_session2.sh [--deadline EPOCH] [--only JOB,...]
DRY_RUN=1 bash scripts/pipeline/run_session2.sh
FTH_STOP_AFTER_PREFLIGHT=1 bash scripts/pipeline/run_session2.sh [--deadline EPOCH]
```

Jobs run in the order of PRESPEC section 3. The job loop stops at the first job that does not fit
before the deadline (a job whose weights are not listed is only skipped), so the jobs missing
after an early end are always the last ones; the final `run/STATUS` reads "session 2 finished;
not run for time: ..." or "session 2 finished (all jobs run)". Any other end leaves "session 2
STOPPED (exit N) ...", and `finish.sh` records `REACHED_TEST_DATA=no` only after such a terminal
status.

The last form is the rehearsal before the freeze (`launch_session2.sh --rehearsal`): without
`FTH_UNSEAL_TEST` and without the freeze files it runs setup, model, weights verification and
the pre-flight check, writes "REHEARSAL FINISHED: preflight passed|failed ..." to `run/STATUS`
and stops. Every test-split stage refuses in this mode, and the combination with
`FTH_UNSEAL_TEST=1` is refused.

| Script | What it does |
|---|---|
| `44_test_clips_prep.sh` | Display-only clips, after the primary inference; non-fatal (own marker `test_clips_prep`). |
| `39_preflight.sh` | Pre-flight check (PRESPEC section 3), after the weights are verified and before any test file exists. Downloads the 50 validation patients into `data/preflight/camus` (fallback `upload/camus_val.tar`), prepares them into `data/preflight/prep` (the test tree is untouched), runs `42_test_infer.sh preflight:ARM` for vlm_a_ep3, vlm_a_ep6, detector and unet on the clean LV/LA queries of the first 25 validation patients (200 per arm), and compares with the session-1 validation files uploaded with the weights (`run/weights/preflight_ref/`, listed in `weights.sha256`) using `preflight_compare.py`: per arm, agreement mean IoU >= 0.97 (a box against a miss counts 0) and \|mean IoU vs reference, new - session 1\| <= 0.01. Writes `run/out/preflight.json`. On failure `run_session2.sh` writes "PREFLIGHT FAILED ..." to `run/STATUS`, collects and stops before `40_test_data.sh`. |
| `40_test_data.sh` | Downloads the 50 test patients only: ED/ES files, cfg, half-sequences (`download_camus.py --include-test --patient-splits test`). Fallback: `upload/camus_test.tar`. Writes a sha256 manifest. |
| `41_test_prep.sh` | Builds `index_test.json`. Runs `prep_data --split test`: 1,600 queries including warps, and the warp truth. Runs `prep_clips --split test`: A4C, ImageQuality Good, usable half-sequences. Writes the LA-mask frame count (reported against 197 = 99 A2C + 98 A4C; never fatal). |
| `42_test_infer.sh JOB` | `verify`, an arm of `arms.tsv`, `clips:ARM`, `zeroshot_warp`, or `preflight:ARM` (the same inference path on the pre-flight validation queries). Each job runs exactly once and finished files are read-only. Zero-shot runs clean queries only; its warp queries run per chamber only if its clean test mean IoU exceeds the prior's (`zs_vs_prior.py`). |
| `43_collect_test.sh` | Gathers the test predictions, derived test files, logs and sha256 lists into `run/out/`. |
| `50_analyze_test.sh` | Local. Runs `analyze.py` on the fetched test predictions of every `run_s2/test*/out` folder (first and resumed pods) with the fixed arm names of `arms.tsv`, then the LA count and the GIF case rule. Optional arms that are absent are skipped; a missing required arm (vlm_a_ep3, vlm_a_ep6, detector, unet) stops it unless `FTH_ALLOW_MISSING_REQUIRED=1` (printed in `summary.md`). |
| `35_analyze_val.sh` | Local, after session 1. The validation counterpart, followed by `check_gates.py`. |

Both analysis wrappers also write `wording.md` with `scripts/fill_wording.py`: the PRESPEC
section-5 sentences filled by their rules (cross-validation from `results/cv/metrics_cv.json` if
present; otherwise "pending"). On validation the file says it is not the test result.

**Clips** (`scripts/prep_clips.py`) are for display only:
- One query per frame per structure: `<pid>_<view>_f<NN>|<lv|la>|clip`, with phase `f<NN>` and
  cond `clip`.
- Frame order and the ED/ES indices come from the cfg (`clips_meta_<split>.json`, under `data/`).
- Clip rows are never passed to `analyze.py`.

The session-2 scripts are tested on synthetic data in `tests/` (`test_session2_scripts.py`,
`test_session2_pieces.py`, `test_stage_errexit.py`). Before the freeze the whole chain was also
rehearsed on CPU on a synthetic CAMUS tree with the operator's tools (not part of this
repository): freeze commit, upload, fallback data, weights, refusals, a pre-flight that fails
and stops before the test data, the relaunch that passes, and the analysis.

## Safety rules added before the freeze (2026-11-26 review)

- **Absent structures.** A structure the reference mask lacks gets no query, no warp, no warp
  truth and no training sample. The count is in the prep report. Every consumer derives its
  expected rows from the references that exist.
- **Incomplete files are errors, not misses.**
  - `analyze.py`, `analyze_cv.py` and `choose_main_recipe.py` refuse prediction files that lack
    expected rows. `--allow-missing-rows` overrides and the count is printed in `summary.md`.
  - `select_arms.py` admits an arm only with its stage marker done, and for the test split only
    when the file is listed in `preds_test.sha256` with a matching checksum.
- **Freeze.**
  - `freeze_check.sh` checks that the freeze commit contains the test-session tree and that the
    working tree equals it for code and frozen inputs. `launch_session2.sh` and
    `50_analyze_test.sh` call it.
  - Display code (`scripts/make_figures.py`, `scripts/make_gif.py`, `src/fth/figures.py`)
    computes no reported number: it must be in the freeze commit but is left out of the
    comparison, so it may change after the freeze (each change logged in PRESPEC section 8).
  - `make_public_tarball.sh` with a commit refuses a commit without the minimum entries.
- **Required arms.** `vlm_a_ep3`, `vlm_a_ep6`, `detector`, `unet` (`check_required_arms.py`).
  - `freeze_weights_manifest.sh`, the launcher preflight and `run_session2.sh` stop if any is
    unlisted or incomplete.
  - `run_session2.sh` checks the main recipe, the required arms and the model download, and runs
    the pre-flight check, before `40_test_data.sh`.
  - The pre-flight references (the session-1 validation files of the four arms) are required in
    the same way: `freeze_weights_manifest.sh` copies them from `run_s1/pod1/out/preds`
    (`FTH_PREFLIGHT_REF_DIR`) to `<weights>/preflight_ref/` and lists them; they are never in git.
- **Precondition L.** The analysis writes precondition L. If L does not hold, `summary.md`
  prints outcome D instead of P1/P2. The share table and the cross-validation follow the
  interpretability rule.
- **Zero-area answers.** `parse_answer` gives them the status `zero_area`, counted separately;
  IoU is 0 as before.
- **Optional item `mergecheck`.** Merged vs unmerged LoRA on 200 fixed validation queries
  (`scripts/mergecheck.py`).
