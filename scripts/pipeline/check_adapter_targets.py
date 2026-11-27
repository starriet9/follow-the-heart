"""Assert from the saved LoRA weights whether the vision tower carries LoRA adapters.

Usage: python -I scripts/pipeline/check_adapter_targets.py ADAPTER_DIR --expect-vision yes|no
           [--out JSON]
Reads the tensor names of adapter_model.safetensors (header only, no weights loaded) and counts
LoRA tensors in the vision tower ('visual.' in the name; the projector 'visual.merger' is listed
separately and must never carry LoRA) and in the language model. With LLaMA-Factory 0.9.5,
lora_target 'all' + freeze_vision_tower true excludes 'visual.patch_embed' and 'visual.blocks';
with freeze_vision_tower false the linear layers of 'visual.blocks' are targeted as well
('patch_embed' is excluded as a LoRA conflict key; the projector stays out because
freeze_multi_modal_projector is true). Exit code 1 if the expectation is not met.
"""
import argparse
import json
import os
import struct
import sys


def tensor_names(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    return [k for k in header if k != "__metadata__"]


def summarize(names):
    lora = [k for k in names if "lora_" in k]
    merger = [k for k in lora if "visual.merger" in k]
    vision = [k for k in lora if "visual." in k and "visual.merger" not in k]
    language = [k for k in lora if "visual." not in k]
    return {"n_lora_tensors": len(lora), "n_vision_tower": len(vision),
            "n_projector": len(merger), "n_language_model": len(language),
            "vision_examples": sorted(vision)[:3], "language_examples": sorted(language)[:3]}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("adapter")
    ap.add_argument("--expect-vision", required=True, choices=["yes", "no"])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    s = summarize(tensor_names(os.path.join(a.adapter, "adapter_model.safetensors")))
    want = a.expect_vision == "yes"
    errs = []
    if s["n_language_model"] == 0:
        errs.append("no LoRA tensors in the language model")
    if s["n_projector"]:
        errs.append("LoRA tensors in the projector (must stay frozen)")
    if want and s["n_vision_tower"] == 0:
        errs.append("expected LoRA on the vision tower, found none")
    if not want and s["n_vision_tower"]:
        errs.append(f"vision tower carries {s['n_vision_tower']} LoRA tensors (main recipe: none)")
    s.update(expect_vision=want, ok=not errs, errors=errs)
    print(json.dumps(s, indent=1))
    if a.out:
        json.dump(s, open(a.out, "w"), indent=1)
    sys.exit(1 if errs else 0)


if __name__ == "__main__":
    main()
