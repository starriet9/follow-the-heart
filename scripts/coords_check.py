"""Coordinate-convention check for the zero-shot (base) VLM on synthetic rectangles.

Run on the GPU machine before zero-shot inference (session 1, after prep):
    python -I scripts/coords_check.py all --model MODEL [--index data/derived/index_trainval.json]
        [--work run/coords] [--out results/coords_synthetic.json] [--n 48] [--batch 12]
Sub-commands `make`, `run` and `score` do the three steps separately (`score` needs no model).

`make` renders one bright rectangle on dark noise at each of the study's input sizes (the
distinct VLM sizes of the frame index, long side 560, multiples of 28). Each image is paired
with the most frequent original CAMUS size that maps to it, so the candidate conventions give
different boxes. `run` asks the base model for the box with a prompt in the study's JSON format,
feeding the image at its prepared size exactly as scripts/vlm_infer.py does (no resizing; the
vision grid is asserted). `score` maps each answer to model-input pixels under four candidate
conventions and reports IoU against the drawn rectangle:
  model_input_px   coordinates of the image the model saw
  original_px      coordinates of the original (larger) CAMUS frame
  norm_1000        0-1000 normalized
  norm_1           0-1 normalized
The best convention (highest median IoU) and the parse rate are written to --out.
"""
import argparse
import collections
import json
import os

import numpy as np

PROMPT = ("This is a synthetic test image. Locate the bright white rectangle. If you can locate "
          'it, answer with JSON {"present": true, "bbox_2d": [x1, y1, x2, y2]} giving exactly one '
          "bounding box in pixel coordinates of this image. If you cannot locate it, answer "
          '{"present": false}.')
CONVENTIONS = ("model_input_px", "original_px", "norm_1000", "norm_1")


def size_pairs(index):
    """[(w, h, W, H)]: each distinct VLM size with its most frequent original size."""
    from fth.sizing import vlm_size
    by = collections.defaultdict(collections.Counter)
    for r in index:
        by[vlm_size(r["W"], r["H"])][(r["W"], r["H"])] += 1
    return [(w, h) + by[(w, h)].most_common(1)[0][0] for (w, h) in sorted(by)]


def make(index_path, work, n, seed=0):
    from PIL import Image
    pairs = size_pairs(json.load(open(index_path)))
    rng = np.random.default_rng(seed)
    os.makedirs(os.path.join(work, "img"), exist_ok=True)
    qs = []
    for i in range(n):
        w, h, W, H = pairs[i % len(pairs)]
        img = rng.normal(40, 12, (h, w)).clip(0, 255)
        bw = int(rng.integers(max(30, w // 10), w // 2))
        bh = int(rng.integers(max(30, h // 10), h // 2))
        x1, y1 = int(rng.integers(5, w - bw - 5)), int(rng.integers(5, h - bh - 5))
        img[y1:y1 + bh, x1:x1 + bw] = rng.normal(235, 8, (bh, bw)).clip(0, 255)
        rel = f"img/syn{i:03d}.png"
        Image.fromarray(img.astype(np.uint8)).save(os.path.join(work, rel))
        qs.append({"qid": f"syn{i:03d}", "image": rel, "w": w, "h": h, "W": W, "H": H,
                   "gt_input_px": [x1, y1, x1 + bw, y1 + bh]})
    json.dump(qs, open(os.path.join(work, "queries.json"), "w"), indent=0)
    return qs


def run(model_path, work, batch=12, max_new_tokens=128, device=None):
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    MIN_PIXELS, MAX_PIXELS = 28 * 28 * 4, 28 * 28 * 1600   # as scripts/vlm_infer.py
    qs = json.load(open(os.path.join(work, "queries.json")))
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dt = torch.bfloat16 if dev.startswith("cuda") else torch.float32
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path, dtype=dt, attn_implementation="sdpa").to(dev).eval()
    proc = AutoProcessor.from_pretrained(model_path, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
    proc.tokenizer.padding_side = "left"
    qs = sorted(qs, key=lambda q: (q["h"], q["w"]))
    out = []
    i = 0
    while i < len(qs):
        b = [qs[i]]
        while i + len(b) < len(qs) and len(b) < batch and \
                (qs[i + len(b)]["w"], qs[i + len(b)]["h"]) == (b[0]["w"], b[0]["h"]):
            b.append(qs[i + len(b)])
        i += len(b)
        msgs = [[{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
                for _ in b]
        texts = [proc.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                 for m in msgs]
        imgs = [Image.open(os.path.join(work, q["image"])).convert("RGB") for q in b]
        inp = proc(text=texts, images=imgs, padding=True, return_tensors="pt").to(dev)
        for q, (_, gh, gw) in zip(b, inp["image_grid_thw"].tolist()):
            if (gw * 14, gh * 14) != (q["w"], q["h"]):
                raise AssertionError(f"{q['image']} was resized by the processor")
        with torch.no_grad():
            o = model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False,
                               temperature=None, top_p=None, top_k=None)
        txt = proc.batch_decode(o[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)
        out += [{"qid": q["qid"], "raw": t} for q, t in zip(b, txt)]
    with open(os.path.join(work, "raw.jsonl"), "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    return out


def to_input_px(b, q, conv):
    w, h, W, H = q["w"], q["h"], q["W"], q["H"]
    if conv == "model_input_px":
        return list(b)
    if conv == "original_px":
        return [b[0] * w / W, b[1] * h / H, b[2] * w / W, b[3] * h / H]
    if conv == "norm_1000":
        return [b[0] / 1000 * w, b[1] / 1000 * h, b[2] / 1000 * w, b[3] / 1000 * h]
    if conv == "norm_1":
        return [b[0] * w, b[1] * h, b[2] * w, b[3] * h]
    raise ValueError(conv)


def score(queries, raws):
    from fth.boxes import iou
    from fth.prompts import parse_answer
    byq = {q["qid"]: q for q in queries}
    status = collections.Counter()
    ious = {c: [] for c in CONVENTIONS}
    for r in raws:
        q = byq[r["qid"]]
        p = parse_answer(r["raw"])
        status[p["status"]] += 1
        for c in CONVENTIONS:
            ious[c].append(iou(to_input_px(p["box"], q, c), q["gt_input_px"])
                           if p["box"] is not None else 0.0)
    conv = {c: {"median_iou": float(np.median(v)) if v else None,
                "mean_iou": float(np.mean(v)) if v else None,
                "share_iou_ge_0.5": float(np.mean(np.array(v) >= 0.5)) if v else None}
            for c, v in ious.items()}
    best = max(conv, key=lambda c: (conv[c]["median_iou"] or -1))
    n = sum(status.values())
    return {"n": n, "status": dict(status), "parse_rate": status["box"] / n if n else None,
            "conventions": conv, "best_convention": best,
            "best_is_model_input_px": best == "model_input_px",
            "sizes": sorted({(q["w"], q["h"], q["W"], q["H"]) for q in queries}),
            "prompt": PROMPT,
            "note": "boxes of the zero-shot arm are read as model-input pixels; this check tells "
                    "whether that is the base model's convention at the study's input sizes"}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["make", "run", "score", "all"])
    ap.add_argument("--model", default=None)
    ap.add_argument("--index", default="data/derived/index_trainval.json")
    ap.add_argument("--work", default="run/coords")
    ap.add_argument("--out", default="results/coords_synthetic.json")
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    if a.cmd in ("make", "all"):
        make(a.index, a.work, a.n)
    if a.cmd in ("run", "all"):
        if not a.model:
            raise SystemExit("--model is required")
        run(a.model, a.work, a.batch, device=a.device)
    if a.cmd in ("score", "all"):
        qs = json.load(open(os.path.join(a.work, "queries.json")))
        raws = [json.loads(x) for x in open(os.path.join(a.work, "raw.jsonl")) if x.strip()]
        res = score(qs, raws)
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1)
        print(json.dumps({k: res[k] for k in ("n", "parse_rate", "best_convention")}),
              {c: round(v["median_iou"] or 0, 3) for c, v in res["conventions"].items()})


if __name__ == "__main__":
    main()
