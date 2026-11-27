# follow-the-heart

**Status (2026-11-27): the analysis plan is frozen and the test set has not been opened.** Results on the test set will be added in a later commit. Nothing in this repository is a test result yet.

## What this is

A vision-language model (VLM) fine-tuned on box labels can put its box on the right cardiac structure. This study asks a second question: when the same patient's image changes between end-diastole and end-systole, how much of that change do the model's boxes follow?

- **Data.** CAMUS (public echocardiography): 400 / 50 / 50 patients for training / validation / test; apical two- and four-chamber views; end-diastolic and end-systolic frames.
- **Models compared.** An image-blind prior box, a zero-shot VLM, Qwen2.5-VL-7B tuned with LoRA, a detector trained on the same boxes, and a U-Net trained on masks.
- **Two measurements.** Where the box is (IoU, read against the image-blind prior box), and how much of the within-patient change it follows (the slope of predicted on reference box-edge change).
- **Scope.** One center, one vendor, apical views, single frames, large structures. Research prototype, not for clinical use.

## Where to look

| File | Content |
|---|---|
| `SPEC.md` | Design, arms, relation to prior work, references |
| `PRESPEC.md` | The frozen plan: endpoints, statistics, the sentences that will be written for each possible outcome, what was seen before the freeze, and a log of deviations |
| `results/val_session1/` | Validation-split results (50 patients). These are not test results |
| `weights.sha256` | Checksums of the trained weights that the test run will use |
| `scripts/pipeline/` | The pipeline for training and for the single test run |

The test set is run once, with the code and weights of this commit. `PRESPEC.md` section 3 says what happens if that run is interrupted.

## Data and licenses

- Code: MIT (`LICENSE`).
- CAMUS is distributed under CC BY-NC-SA 4.0 by its authors (Leclerc et al., IEEE Trans Med Imaging 2019; full reference in `SPEC.md`). No CAMUS file is redistributed here; `scripts/download_camus.py` fetches the dataset from its source.
- Trained model weights are not released.

## How this was made

I set the question and the direction, designed the workflow, and made the decisions along the way: which experiments to add, what to fix in advance, and when to open the test set. I used AI coding agents to draft the design documents, write the code and run the experiments, and I had separate agents, with no access to the working context, review the code and the analysis plan before the freeze. I am responsible for every claim.
