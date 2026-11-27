"""Write configs/lf/*.yaml from the run table in lf_runs.py (deterministic; overwrites).

Usage (from the repository root): python -I scripts/pipeline/make_lf_configs.py [--out configs/lf]
           [--check]   (exit 1 if the files on disk differ from what would be written)
"""
import argparse
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


R = _load("lf_runs")

TEMPLATE = """# LLaMA-Factory 0.9.5 LoRA SFT config: {desc}
# Written by scripts/pipeline/make_lf_configs.py from scripts/pipeline/lf_runs.py; checked by
# scripts/pipeline/check_lf_config.py. Paths are relative to the repository root and are
# overridden on the command line by scripts/pipeline/20_train_vlm.sh.
### model
model_name_or_path: Qwen/Qwen2.5-VL-7B-Instruct
trust_remote_code: true
# images are 560 px on the long side, multiples of 28 (<= 313,600 px): never resized
image_max_pixels: 1254400
image_min_pixels: 3136
{adapter}
### method
stage: sft
do_train: true
finetuning_type: lora
lora_rank: 16
lora_alpha: 32
lora_dropout: 0.0
lora_target: all
freeze_vision_tower: {fvt}
freeze_multi_modal_projector: true

### dataset
dataset: {dataset}
dataset_dir: data/prep/lf
template: qwen2_vl
cutoff_len: 2048
overwrite_cache: false
preprocessing_num_workers: 16
preprocessing_batch_size: 50
dataloader_num_workers: 4

### output
output_dir: run/vlm/{name}
logging_steps: {log}
{save}
overwrite_output_dir: true
report_to: none

### train
per_device_train_batch_size: 4
gradient_accumulation_steps: 4
learning_rate: 1.0e-4
num_train_epochs: 3.0
max_steps: {steps}
lr_scheduler_type: cosine
warmup_ratio: 0.1
bf16: true
seed: {seed}
"""


def describe(name):
    if name in R.SMOKES:
        return (f"{R.SMOKE_STEPS}-step smoke test of the VLM-A recipe"
                + (" with LoRA on the vision tower" if R.SMOKES[name] else "")
                + "; measures s/step and peak GPU memory; no checkpoint.")
    base = name[:-3] if name.endswith("_s2") else name
    r = R.RUNS[base]
    what = {"camus_A": "expert-derived boxes of the 400 training patients",
            "camus_B": "expert-derived boxes of the first 100 training patients (same optimizer "
                       "steps as VLM-A)",
            "camus_C": "camus_B + detector-labeled samples of the other 300 patients (same "
                       "optimizer steps as VLM-A)"}.get(
        r["dataset"], f"cross-validation fold: the 320 training patients outside "
                      f"{r['dataset'].replace('camus_A_', '')}")
    vt = "; LoRA also on the vision tower (projector frozen)" if not r["freeze_vision_tower"] else ""
    ep = (f"stage 2: epochs 4-6 from the stage-1 final adapter, fresh optimizer, second cosine "
          f"cycle" if name.endswith("_s2") else "stage 1: epochs 1-3 from the base model")
    return (f"{base}, {what}, seed {r['seed']}{vt}; {ep}; {r['steps']} steps, an adapter every "
            f"{r['save_steps']} steps (one epoch).")


def render(name):
    e = R.expected(name)
    adapter = ""
    if e["adapter_name_or_path"]:
        adapter = ("# continue training this adapter (overridden on the command line)\n"
                   f"adapter_name_or_path: {e['adapter_name_or_path']}\n")
    save = ('save_strategy: "no"' if e["save_strategy"] == "no" else
            f"save_strategy: steps\nsave_steps: {e['save_steps']}\nsave_only_model: true")
    return TEMPLATE.format(desc=describe(name), adapter=adapter,
                           fvt="true" if e["freeze_vision_tower"] else "false",
                           dataset=e["dataset"], name=name,
                           log=1 if name in R.SMOKES else 10, save=save,
                           steps=e["max_steps"], seed=e["seed"])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="configs/lf")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    want = {f"{n}.yaml": render(n) for n in R.all_config_names()}
    have = {f for f in os.listdir(a.out) if f.endswith(".yaml")}
    if a.check:
        bad = sorted(f for f in want if not os.path.isfile(os.path.join(a.out, f))
                     or open(os.path.join(a.out, f)).read() != want[f])
        extra = sorted(have - set(want))
        for f in bad:
            print("differs or missing:", f)
        for f in extra:
            print("not in the run table:", f)
        sys.exit(1 if bad or extra else 0)
    for f in sorted(have - set(want)):
        os.remove(os.path.join(a.out, f))
        print("removed", f)
    for f, txt in want.items():
        open(os.path.join(a.out, f), "w").write(txt)
    print(f"wrote {len(want)} configs to {a.out}")


if __name__ == "__main__":
    main()
