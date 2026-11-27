"""Batched greedy inference with Qwen2.5-VL-7B-Instruct (base or base + LoRA adapter).

Usage (from the repository root):
    python -I scripts/vlm_infer.py --model Qwen/Qwen2.5-VL-7B-Instruct --split val
        [--adapter RUN/checkpoint-400] [--prep data/prep] [--conds clean] [--limit N]
        [--batch 12] [--max-new-tokens 64|128] --out results/preds/<arm>_val.jsonl

Input: queries_<split>.json written by scripts/prep_data.py (or --queries PATH); image paths
are relative to --prep. Images are fed at their prepared size (long side 560, both sides
multiples of 28): the processor's pixel limits are wide enough that it never resizes, and
the script asserts that the vision grid equals the PNG size for every image.
Output: one contract row per query (src/fth/predio.py) with 'raw' (the model text), status
from fth.prompts.parse_answer and box_norm = parsed box / (PNG width, height). Queries are
sorted by image size so that each batch holds same-size images. The run is resumable: rows
whose qid is already in --out are skipped and new rows are appended (flushed per batch); the
adapter sha256 is recorded in <out>.source.json, and resuming with a different adapter (or base
model) is refused.
A timing JSON (<out>.timing.json) records queries, seconds, s/query, batch size, the model
revision and the adapter path and sha256 of its weights file.
bf16 on CUDA, fp32 on CPU. Default max_new_tokens: 64 with an adapter, 128 without.
"""
import argparse
import hashlib
import json
import os
import re
import time

from fth.predio import prediction_row, read_predictions
from fth.prompts import parse_answer

MIN_PIXELS = 28 * 28 * 4          # 3,136
MAX_PIXELS = 28 * 28 * 1600       # 1,254,400 (> 560 x 560 = 313,600)


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def adapter_weights_file(adapter):
    for name in ("adapter_model.safetensors", "adapter_model.bin"):
        p = os.path.join(adapter, name)
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(f"no adapter weights in {adapter}")


def model_revision(model_path, config):
    """Commit hash of the model: from a hub-cache snapshot path, or the config's _commit_hash."""
    m = re.search(r"snapshots/([0-9a-f]{40})", os.path.realpath(model_path))
    if m:
        return m.group(1)
    rev = getattr(config, "_commit_hash", None)
    if rev:
        return rev
    p = os.path.join(model_path, ".fth_revision")  # written by the pipeline's setup stage
    return open(p).read().strip() if os.path.isfile(p) else None


def check_source(out, adapter_sha):
    """Resume guard: rows already in `out` must come from the same adapter (None = base model).
    The adapter of a file is recorded in <out>.source.json at the first batch (older files:
    <out>.timing.json). Raises SystemExit on a mismatch, and when rows exist without either
    sidecar (their adapter cannot be checked). Returns the recorded sha (or 'none')."""
    if os.path.isfile(out + ".source.json"):
        rec = json.load(open(out + ".source.json")).get("adapter_sha256") or "none"
    elif os.path.isfile(out + ".timing.json"):
        rec = (json.load(open(out + ".timing.json")).get("adapter") or {}).get("sha256") or "none"
    else:
        raise SystemExit(f"refusing to resume {out}: it has rows but no {out}.source.json, so the "
                         "adapter of those rows cannot be checked")
    if rec != (adapter_sha or "none"):
        raise SystemExit(f"refusing to resume {out}: its rows come from adapter {rec}, this run "
                         f"uses {adapter_sha or 'none'}")
    return rec


def repair_torn_tail(path):
    """An interrupted run can leave a partly written last line; it is an unanswered query, so it
    is cut off (logged) and the query is asked again. Complete lines are never changed."""
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        return 0
    with open(path, "rb") as f:
        data = f.read()
    if data.endswith(b"\n"):
        return 0
    keep = data.rfind(b"\n") + 1
    with open(path, "r+b") as f:
        f.truncate(keep)
    print(f"cut a partly written last line ({len(data) - keep} bytes) of {path}", flush=True)
    return len(data) - keep


def done_qids(path):
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        return set()
    preds, _ = read_predictions(path)
    return {f"{k[0]}|{k[1]}|{k[2]}" for k in preds}


def order_queries(qs):
    """Stable sort by image size so batches hold same-size images."""
    return sorted(qs, key=lambda q: (q["h"], q["w"]))


def batches(qs, bs):
    """Consecutive batches of at most bs queries that never mix image sizes."""
    cur = []
    for q in qs:
        if cur and ((q["w"], q["h"]) != (cur[0]["w"], cur[0]["h"]) or len(cur) == bs):
            yield cur
            cur = []
        cur.append(q)
    if cur:
        yield cur


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, help="hub id or local path")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--prep", default="data/prep")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--split")
    g.add_argument("--queries")
    ap.add_argument("--conds", default=None, help="comma list, e.g. clean (default: all)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--max-new-tokens", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()

    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    if a.threads:
        torch.set_num_threads(a.threads)
    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    max_new = a.max_new_tokens or (64 if a.adapter else 128)

    qpath = a.queries or os.path.join(a.prep, f"queries_{a.split}.json")
    qs = json.load(open(qpath))
    if a.conds:
        keep = set(a.conds.split(","))
        qs = [q for q in qs if q["cond"] in keep]
    if a.limit:
        qs = qs[:a.limit]
    n_total = len(qs)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    adapter_sha = sha256_file(adapter_weights_file(a.adapter)) if a.adapter else None
    repair_torn_tail(a.out)
    done = done_qids(a.out)
    if done:
        check_source(a.out, adapter_sha)
    qs = order_queries([q for q in qs if q["qid"] not in done])
    print(json.dumps({"queries": n_total, "already_done": n_total - len(qs), "todo": len(qs),
                      "device": dev, "batch": a.batch, "max_new_tokens": max_new}), flush=True)
    if not qs:
        print("nothing to do (all qids already written)")
        return

    t0 = time.time()
    dt = torch.bfloat16 if dev.startswith("cuda") else torch.float32
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        a.model, dtype=dt, attn_implementation="sdpa").to(dev)
    revision = model_revision(a.model, model.config)
    adapter_info = None
    if a.adapter:
        from peft import PeftModel
        wf = adapter_weights_file(a.adapter)
        adapter_info = {"path": os.path.relpath(a.adapter) if not os.path.isabs(a.adapter)
                        else os.path.basename(os.path.normpath(a.adapter)),
                        "weights_file": os.path.basename(wf), "sha256": sha256_file(wf)}
        model = PeftModel.from_pretrained(model, a.adapter).merge_and_unload()
    model.eval()
    proc = AutoProcessor.from_pretrained(a.model, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
    proc.tokenizer.padding_side = "left"
    load_s = time.time() - t0

    def run(batch):
        msgs = [[{"role": "user", "content": [{"type": "image"},
                                              {"type": "text", "text": q["prompt"]}]}]
                for q in batch]
        texts = [proc.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                 for m in msgs]
        imgs = [Image.open(os.path.join(a.prep, q["image"])).convert("RGB") for q in batch]
        for q, im in zip(batch, imgs):
            if im.size != (q["w"], q["h"]):
                raise AssertionError(f"{q['image']}: PNG {im.size} != query {q['w']}x{q['h']}")
        inp = proc(text=texts, images=imgs, padding=True, return_tensors="pt").to(dev)
        for q, (_, gh, gw) in zip(batch, inp["image_grid_thw"].tolist()):
            if (gw * 14, gh * 14) != (q["w"], q["h"]):
                raise AssertionError(f"{q['image']}: processor grid {gw * 14}x{gh * 14} != PNG "
                                     f"{q['w']}x{q['h']} (image was resized)")
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=max_new, do_sample=False,
                                 temperature=None, top_p=None, top_k=None)
        txt = proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)
        rows = []
        for q, t in zip(batch, txt):
            p = parse_answer(t)
            b = p["box"]
            bn = None if b is None else [b[0] / q["w"], b[1] / q["h"], b[2] / q["w"],
                                         b[3] / q["h"]]
            rows.append(prediction_row(q["pid"], q["view"], q["phase"], q["struct"], q["cond"],
                                       p["status"], bn, raw=t))
        return rows

    if not os.path.isfile(a.out + ".source.json"):   # written atomically, before any row
        with open(a.out + ".source.json.tmp", "w") as f:
            json.dump({"adapter_sha256": adapter_sha, "model_revision": revision}, f, indent=1)
        os.replace(a.out + ".source.json.tmp", a.out + ".source.json")
    t1, n = time.time(), 0
    with open(a.out, "a") as f:
        for i, b in enumerate(batches(qs, a.batch)):
            for r in run(b):
                f.write(json.dumps(r) + "\n")
            f.flush()
            n += len(b)
            if i % 10 == 0:
                print(f"{n}/{len(qs)} {time.time() - t1:.1f}s", flush=True)
    if dev.startswith("cuda"):
        torch.cuda.synchronize()
    secs = time.time() - t1
    import peft
    import transformers
    timing = {"queries_total": n_total, "queries_run": n, "seconds": secs,
              "s_per_query": secs / max(1, n), "load_seconds": load_s, "batch": a.batch,
              "max_new_tokens": max_new, "device": dev, "dtype": str(dt),
              "model": a.model if not os.path.isabs(a.model) else os.path.basename(
                  os.path.normpath(a.model)),
              "model_revision": revision, "adapter": adapter_info,
              "image_processor": type(proc.image_processor).__name__,
              "transformers": transformers.__version__, "peft": peft.__version__,
              "torch": torch.__version__}
    if dev.startswith("cuda"):
        timing["max_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
    json.dump(timing, open(a.out + ".timing.json", "w"), indent=1)
    preds, info = read_predictions(a.out)
    st = {}
    for v in preds.values():
        st[v["status"]] = st.get(v["status"], 0) + 1
    print(json.dumps({"done": len(preds), "status": st, "reader": info, **{
        k: timing[k] for k in ("seconds", "s_per_query", "model_revision")}}), flush=True)


if __name__ == "__main__":
    main()
