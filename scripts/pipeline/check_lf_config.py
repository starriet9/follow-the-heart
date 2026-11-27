"""Assert that LLaMA-Factory configs carry the frozen LoRA recipe of PRESPEC section 1.

Usage (from the repository root):
    python -I scripts/pipeline/check_lf_config.py [configs/lf/*.yaml] [--sizes data/prep/queries_val.json]

Checks every key of FROZEN, the per-run dataset / seed / step count of RUNS, that the image pixel
limits never resize our images (long side 560, multiples of 28; with --sizes the actual sizes of
a prepared split are checked too), and that no key outside KNOWN_KEYS appears (catches typos such
as 'lora_ranks'). Exits non-zero with a list of every violation.
"""
import argparse
import glob
import json
import os
import sys

import yaml

import importlib.util as _ilu

_spec = _ilu.spec_from_file_location(
    "lf_runs", os.path.join(os.path.dirname(os.path.abspath(__file__)), "lf_runs.py"))
LF = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(LF)

FROZEN = {
    "model_name_or_path": "Qwen/Qwen2.5-VL-7B-Instruct",
    "stage": "sft", "do_train": True, "finetuning_type": "lora",
    "lora_rank": 16, "lora_alpha": 32, "lora_dropout": 0.0, "lora_target": "all",
    "freeze_multi_modal_projector": True,
    "template": "qwen2_vl", "cutoff_len": 2048,
    "per_device_train_batch_size": 4, "gradient_accumulation_steps": 4,
    "learning_rate": 1.0e-4, "lr_scheduler_type": "cosine", "warmup_ratio": 0.1,
    "bf16": True, "num_train_epochs": 3.0,
}
# per-config expectations (dataset, seed, max_steps, save strategy/steps, freeze_vision_tower,
# start adapter) come from the run table
RUNS = {n: LF.expected(n) for n in LF.all_config_names()}
KNOWN_KEYS = set(FROZEN) | {
    "trust_remote_code", "image_max_pixels", "image_min_pixels", "adapter_name_or_path",
    "dataset", "dataset_dir", "overwrite_cache", "preprocessing_num_workers",
    "preprocessing_batch_size", "dataloader_num_workers", "output_dir", "logging_steps",
    "save_strategy", "save_steps", "save_only_model", "overwrite_output_dir", "report_to",
    "max_steps", "seed", "freeze_vision_tower"}
VLM_LONG, PATCH = 560, 28


def check(path, sizes=None):
    name = os.path.splitext(os.path.basename(path))[0]
    cfg = yaml.safe_load(open(path))
    errs = []
    for k, v in FROZEN.items():
        if cfg.get(k) != v:
            errs.append(f"{k} = {cfg.get(k)!r}, expected {v!r}")
    if name not in RUNS:
        errs.append("unknown run name (add it to RUNS)")
    else:
        for k, v in RUNS[name].items():
            if k == "save_steps" and v is None:
                continue
            if cfg.get(k) != v:
                if k == "adapter_name_or_path" and v is None:
                    errs.append("adapter_name_or_path set in a run that starts from the base model")
                else:
                    errs.append(f"{k} = {cfg.get(k)!r}, expected {v!r}")
    if cfg.get("output_dir") != f"run/vlm/{name}":
        errs.append(f"output_dir = {cfg.get('output_dir')!r}, expected 'run/vlm/{name}'")
    for k in sorted(set(cfg) - KNOWN_KEYS):
        errs.append(f"unexpected key {k!r}")
    # pixel limits: our largest image is 560 x 560, smallest side 28-multiple
    mx, mn = cfg.get("image_max_pixels", 0), cfg.get("image_min_pixels", 10 ** 9)
    if mx < VLM_LONG * VLM_LONG:
        errs.append(f"image_max_pixels {mx} < {VLM_LONG * VLM_LONG}: 560x560 would be resized")
    for w, h in sizes or []:
        if not (mn <= w * h <= mx) or w % PATCH or h % PATCH:
            errs.append(f"image size {w}x{h} would be resized")
    return name, cfg, errs


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("configs", nargs="*")
    ap.add_argument("--sizes", default=None, help="queries JSON whose (w, h) sizes are checked")
    a = ap.parse_args()
    paths = a.configs or sorted(glob.glob("configs/lf/*.yaml"))
    sizes = None
    if a.sizes:
        sizes = sorted({(q["w"], q["h"]) for q in json.load(open(a.sizes))})
    bad = 0
    for p in paths:
        name, cfg, errs = check(p, sizes)
        steps = cfg.get("max_steps")
        print(f"{'OK  ' if not errs else 'FAIL'} {name}: dataset={cfg.get('dataset')} "
              f"seed={cfg.get('seed')} max_steps={steps} save={cfg.get('save_strategy')}"
              f"/{cfg.get('save_steps', '-')} warmup={cfg.get('warmup_ratio')} "
              f"vision_lora={not cfg.get('freeze_vision_tower', True)}")
        for e in errs:
            print(f"     - {e}")
        bad += bool(errs)
    if sizes:
        print(f"image sizes checked: {len(sizes)} ({sizes[0]} .. {sizes[-1]})")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
