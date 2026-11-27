"""Check that merging the LoRA into the bf16 weights (the path of scripts/vlm_infer.py) gives the
same boxes as the unmerged adapter (PEFT active). Display of a numerical detail, used in no
metric.

Usage (on the GPU machine): python -I scripts/mergecheck.py --model MODEL --adapter ADAPTER_DIR
           [--prep data/prep] [--split val] [--n 200] [--batch 12] [--out run/out/mergecheck.json]
The same n fixed clean queries (every k-th of the split's clean queries sorted by qid) are run
twice with greedy decoding: adapter unmerged, then merged (merge_and_unload). Written: share of
identical answers (same status and, for boxes, identical coordinates), max and mean absolute
coordinate difference (pixels of the model input) and mean IoU over the pairs where both runs
gave a box.
"""
import argparse
import json
import os
import time

import numpy as np

from fth.boxes import iou
from fth.prompts import parse_answer

MIN_PIXELS, MAX_PIXELS = 28 * 28 * 4, 28 * 28 * 1600


def fixed_queries(qs, n):
    qs = sorted((q for q in qs if q["cond"] == "clean"), key=lambda q: q["qid"])
    step = max(1, len(qs) // n)
    return qs[::step][:n]


def compare(a, b):
    """a, b: {qid: parse_answer result}. Returns the summary dictionary."""
    same, diffs, ious, both = 0, [], [], 0
    for k in a:
        pa, pb = a[k], b[k]
        if pa["status"] == pb["status"] and pa["box"] == pb["box"]:
            same += 1
        if pa["box"] is not None and pb["box"] is not None:
            both += 1
            d = np.abs(np.array(pa["box"]) - np.array(pb["box"]))
            diffs.append(d)
            ious.append(iou(pa["box"], pb["box"]))
    d = np.concatenate(diffs) if diffs else np.zeros(0)
    return {"n": len(a), "share_identical": same / len(a) if a else None,
            "n_both_box": both, "max_abs_coord_diff_px": float(d.max()) if d.size else None,
            "mean_abs_coord_diff_px": float(d.mean()) if d.size else None,
            "mean_iou_between_runs": float(np.mean(ious)) if ious else None}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--prep", default="data/prep")
    ap.add_argument("--split", default="val")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--out", default="run/out/mergecheck.json")
    a = ap.parse_args()
    import torch
    from peft import PeftModel
    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dt = torch.bfloat16 if dev == "cuda" else torch.float32
    qs = fixed_queries(json.load(open(os.path.join(a.prep, f"queries_{a.split}.json"))), a.n)
    base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        a.model, dtype=dt, attn_implementation="sdpa").to(dev)
    model = PeftModel.from_pretrained(base, a.adapter).eval()
    proc = AutoProcessor.from_pretrained(a.model, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
    proc.tokenizer.padding_side = "left"

    def run(m):
        out = {}
        for i in range(0, len(qs), a.batch):
            b = qs[i:i + a.batch]
            msgs = [[{"role": "user", "content": [{"type": "image"},
                                                  {"type": "text", "text": q["prompt"]}]}]
                    for q in b]
            texts = [proc.apply_chat_template(x, tokenize=False, add_generation_prompt=True)
                     for x in msgs]
            imgs = [Image.open(os.path.join(a.prep, q["image"])).convert("RGB") for q in b]
            inp = proc(text=texts, images=imgs, padding=True, return_tensors="pt").to(dev)
            with torch.no_grad():
                o = m.generate(**inp, max_new_tokens=a.max_new_tokens, do_sample=False,
                               temperature=None, top_p=None, top_k=None)
            txt = proc.batch_decode(o[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)
            out.update({q["qid"]: parse_answer(t) for q, t in zip(b, txt)})
        return out

    t0 = time.time()
    unmerged = run(model)
    merged = run(model.merge_and_unload().eval())
    res = compare(unmerged, merged)
    res.update(adapter=os.path.basename(os.path.normpath(a.adapter)), split=a.split,
               seconds=time.time() - t0, dtype=str(dt),
               note="display of a numerical detail; used in no metric")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
