"""U-Net arm: train, infer (contract JSONL) and the reference-mask ceiling of the box path.

Usage (from the repository root):
    .venv/bin/python -I scripts/unet.py train [--prep data/prep] [--split train]
        [--out data/runs/unet_seed0] [--seed 0] [--steps 4000] [--bs 16] [--device cuda|cpu]
    .venv/bin/python -I scripts/unet.py infer --ckpt RUN/model_last.pt --split val
        [--prep data/prep] [--out results/preds/unet_seed0_val.jsonl]
    .venv/bin/python -I scripts/unet.py infer --ckpt RUN/model_last.pt --split val \
        --queries data/prep/queries_clips_val.json --seg data/prep/seg_clips_val.npz --out ...
    .venv/bin/python -I scripts/unet.py ceiling --split val [--prep data/prep]
        [--out results/unet_box_path_ceiling_val.json]

Recipe and the label map -> boxes path: src/fth/seg.py. Training uses seg_<split>.npz (288 x 384
arrays from scripts/prep_data.py). Inference predicts every array of seg_<split>.npz (clean and
warped), writes one contract row per query of queries_<split>.json (status 'box' or 'none') and a
summary with the Dice per label on the clean frames (288 x 384). 'ceiling' feeds the reference
masks through the same path (downsampled 288 x 384 mask -> original size -> boxes) and reports
the IoU against the reference boxes of det_<split>.json (and, for warped arrays, against
warp_truth_<split>.json): the best the U-Net arm can reach through this path.
"""
import argparse
import json
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from fth.boxes import iou
from fth.contract import row_for_query, validate_rows, write_jsonl
from fth.prep import DET_STRUCT, QUERY_STRUCTS, WARP_CONDS, warp_name, warp_truth_key
from fth.seg import augment, build_unet, dice_per_label, loss_fn, seg_to_boxes_norm


def default_device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def _boxes_job(args):
    lab, W, H = args
    return seg_to_boxes_norm(lab, int(W), int(H))


def boxes_for(labels, Ws, Hs, workers):
    jobs = list(zip(labels, Ws, Hs))
    if workers <= 1:
        return [_boxes_job(j) for j in jobs]
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(_boxes_job, jobs, chunksize=8))


def cmd_train(a):
    import torch
    if a.threads:
        torch.set_num_threads(a.threads)
    dev = a.device or default_device()
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    tr = np.load(os.path.join(a.prep, f"seg_{a.split}.npz"))
    keys = [str(k) for k in tr["key"]]
    sel = [i for i, k in enumerate(keys) if "_warp_" not in k]
    if a.fold is not None:
        if a.split != "train":
            raise SystemExit("--fold works on the training split only")
        from fth.folds import fold_split
        keep = set(fold_split(a.fold)[0])
        sel = [i for i in sel if keys[i].rsplit("_", 2)[0] in keep]
    if a.max_frames:
        sel = sel[:a.max_frames]
    Xtr = torch.tensor(tr["img"][sel], dtype=torch.float32).unsqueeze(1).div(255).to(dev)
    Ytr = torch.tensor(tr["msk"][sel], dtype=torch.long).to(dev)
    net = build_unet().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=a.steps,
                                                pct_start=0.1)
    n = Xtr.shape[0]
    if n < a.bs:
        raise SystemExit(f"only {n} frames for batch size {a.bs}")
    bf16 = dev.startswith("cuda")
    os.makedirs(a.out, exist_ok=True)
    net.train()
    t0, step, log = time.time(), 0, []
    while step < a.steps:
        perm = torch.randperm(n, device=dev)
        for i in range(0, n - a.bs + 1, a.bs):
            if step >= a.steps:
                break
            idx = perm[i:i + a.bs]
            x, y = augment(Xtr[idx], Ytr[idx])
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=bf16):
                logits = net(x)
            loss = loss_fn(logits.float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            if step % a.log_every == 0 or step == 1 or step == a.steps:
                if bf16:
                    torch.cuda.synchronize()
                log.append({"step": step, "loss": float(loss.item()),
                            "lr": float(sched.get_last_lr()[0]),
                            "elapsed_s": time.time() - t0})
                print(json.dumps(log[-1]), flush=True)
    train_s = time.time() - t0
    torch.save(net.state_dict(), os.path.join(a.out, "model_last.pt"))
    summ = {"arm": "unet", "split": a.split, "fold": a.fold, "frames": n, "seed": a.seed,
            "device": dev,
            "steps": a.steps, "batch": a.bs, "input": [int(Xtr.shape[2]), int(Xtr.shape[3])],
            "optimizer": "AdamW lr 1e-3 wd 1e-4, OneCycleLR pct_start 0.1",
            "augmentation": "affine (scale 0.9-1.1, rot +-0.09 rad, shift +-0.08) + gamma 0.7-1.4",
            "loss": "CE + Dice", "bf16_autocast": bf16, "train_seconds": train_s,
            "s_per_step": train_s / a.steps, "torch": torch.__version__, "log": log}
    json.dump(summ, open(os.path.join(a.out, "train_log.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in summ.items() if k != "log"}), flush=True)


def predict(net, X, dev, bs=32):
    import torch
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            x = torch.tensor(X[i:i + bs], dtype=torch.float32).unsqueeze(1).div(255).to(dev)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                enabled=dev.startswith("cuda")):
                lg = net(x)
            out.append(lg.float().argmax(1).cpu().numpy().astype(np.uint8))
    return np.concatenate(out)


def seg_key_for_query(q):
    key = f"{q['pid']}_{q['view']}_{q['phase']}"
    if q["cond"] in ("clean", "clip"):
        return key
    s, tag = WARP_CONDS[q["cond"]]
    return warp_name(key, s, tag)


def cmd_infer(a):
    import torch
    if a.threads:
        torch.set_num_threads(a.threads)
    dev = a.device or default_device()
    va = np.load(a.seg or os.path.join(a.prep, f"seg_{a.split}.npz"))
    keys = [str(k) for k in va["key"]]
    queries = json.load(open(a.queries or os.path.join(a.prep, f"queries_{a.split}.json")))
    if a.limit:
        queries = queries[:a.limit]
    pos = {k: i for i, k in enumerate(keys)}
    need = sorted({seg_key_for_query(q) for q in queries}, key=pos.__getitem__)
    idx = [pos[k] for k in need]
    net = build_unet()
    net.load_state_dict(torch.load(a.ckpt, map_location="cpu", weights_only=True))
    net.to(dev)
    t0 = time.time()
    pred = predict(net, va["img"][idx], dev)
    boxes = dict(zip(need, boxes_for(pred, va["W"][idx], va["H"][idx], a.workers)))
    infer_s = time.time() - t0
    rows = [row_for_query(q, boxes[seg_key_for_query(q)][q["struct"]]) for q in queries]
    validate_rows(rows, queries, allowed_status=("box", "none"))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    write_jsonl(rows, a.out)
    clean = [i for i, k in enumerate(need) if "_warp_" not in k]
    # on the test split (test frames or test clips) no prediction is compared with a reference
    # during inference (PRESPEC section 3): the Dice is computed for validation data only
    test = a.split == "test"
    summ = {"arm": "unet", "split": a.split, "ckpt": os.path.basename(a.ckpt),
            "rows": len(rows), "none": sum(r["status"] == "none" for r in rows),
            "none_by_struct": {s: sum(r["status"] == "none" for r in rows if r["struct"] == s)
                               for s in QUERY_STRUCTS},
            "dice_clean_288x384": None if test else dice_per_label(pred[clean],
                                                                   va["msk"][idx][clean]),
            "n_clean_frames": len(clean), "arrays_predicted": len(need),
            "infer_seconds_incl_boxes": infer_s, "device": dev}
    sp = a.summary or os.path.splitext(a.out)[0] + "_summary.json"
    json.dump(summ, open(sp, "w"), indent=1)
    print(json.dumps({k: v for k, v in summ.items()
                      if not (test and k == "dice_clean_288x384")}), flush=True)


def cmd_ceiling(a):
    va = np.load(os.path.join(a.prep, f"seg_{a.split}.npz"))
    keys = [str(k) for k in va["key"]]
    det = json.load(open(os.path.join(a.prep, f"det_{a.split}.json")))["images"]
    ref = {}
    for e in det.values():
        ref[e["key"]] = {s: None for s in QUERY_STRUCTS}
        for b, lab in zip(e["boxes"], e["labels"]):
            s = DET_STRUCT[lab]
            ref[e["key"]][s] = [b[0] / e["w"], b[1] / e["h"], b[2] / e["w"], b[3] / e["h"]]
    sel = list(range(len(keys))) if not a.limit else list(range(min(a.limit, len(keys))))
    boxes = boxes_for(va["msk"][sel], va["W"][sel], va["H"][sel], a.workers)
    clean = {s: [] for s in QUERY_STRUCTS}
    missing = {s: 0 for s in QUERY_STRUCTS}
    warp = {}
    truth_path = os.path.join(a.derived, f"warp_truth_{a.split}.json")
    truth = json.load(open(truth_path)) if os.path.isfile(truth_path) else {}
    for i, b in zip(sel, boxes):
        k = keys[i]
        if "_warp_" not in k:
            for s in QUERY_STRUCTS:
                if ref[k][s] is None:
                    continue
                missing[s] += b[s] is None
                clean[s].append(iou(b[s], ref[k][s]))
        elif truth:
            base, rest = k.split("_warp_")
            s, tag = rest.split("_")
            warp.setdefault(f"warp_{s}_{tag}", []).append(
                iou(b[s], truth[warp_truth_key(base, s, tag)]))
    agg = lambda L: {"n": len(L), "mean_iou": float(np.mean(L)) if L else None,  # noqa: E731
                     "min_iou": float(np.min(L)) if L else None,
                     "frac_iou_ge_0.95": float(np.mean(np.array(L) >= 0.95)) if L else None}
    out = {"split": a.split, "path": "reference mask -> 288x384 (nearest) -> original size "
                                     "(nearest) -> boxes (largest component / wall construction)",
           "clean": {s: {**agg(v), "not_constructed": missing[s]} for s, v in clean.items()},
           "warped_chamber": {c: agg(v) for c, v in warp.items()}}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out, indent=1), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--prep", default="data/prep")
    t.add_argument("--split", default="train")
    t.add_argument("--out", default="data/runs/unet_seed0")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--steps", type=int, default=4000)
    t.add_argument("--bs", type=int, default=16)
    t.add_argument("--device", default=None)
    t.add_argument("--log-every", type=int, default=200)
    t.add_argument("--max-frames", type=int, default=0, help="smoke tests only")
    t.add_argument("--fold", type=int, default=None,
                   help="cross-validation: train on the training patients outside fold K")
    t.add_argument("--threads", type=int, default=0)
    i = sub.add_parser("infer")
    i.add_argument("--ckpt", required=True)
    i.add_argument("--prep", default="data/prep")
    i.add_argument("--split", required=True)
    i.add_argument("--out", required=True)
    i.add_argument("--summary", default=None)
    i.add_argument("--queries", default=None,
                   help="query file (default <prep>/queries_<split>.json; clips: "
                        "queries_clips_<split>.json with --seg seg_clips_<split>.npz)")
    i.add_argument("--seg", default=None, help="arrays (default <prep>/seg_<split>.npz)")
    i.add_argument("--device", default=None)
    i.add_argument("--limit", type=int, default=0, help="first N queries (smoke)")
    i.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    i.add_argument("--threads", type=int, default=0)
    c = sub.add_parser("ceiling")
    c.add_argument("--prep", default="data/prep")
    c.add_argument("--derived", default="data/derived")
    c.add_argument("--split", required=True)
    c.add_argument("--out", default=None)
    c.add_argument("--limit", type=int, default=0)
    c.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    a = ap.parse_args()
    if a.cmd == "train":
        cmd_train(a)
    elif a.cmd == "infer":
        cmd_infer(a)
    else:
        a.out = a.out or f"results/unet_box_path_ceiling_{a.split}.json"
        cmd_ceiling(a)


if __name__ == "__main__":
    main()
