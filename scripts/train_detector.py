"""Train the Faster R-CNN detector arm (recipe in src/fth/det.py and PRESPEC section 1).

Usage (from the repository root):
    .venv/bin/python -I scripts/train_detector.py [--prep data/prep] [--split train]
        [--patients-first N] [--out data/runs/det_A_seed0] [--seed 0] [--device cuda|cpu]

--patients-first N trains on the training frames of the first N lines of the training list
(N = 100 for the labeling detector of VLM-C) with the same number of iterations.
Batches: images sampled without replacement in a seeded random order, reshuffled every pass,
incomplete last batch dropped. No augmentation. AMP (float16 autocast + gradient scaling) on
CUDA. Only the last checkpoint is saved (model_last.pt, not released) with train_log.json.
Pretrained COCO weights are downloaded by torchvision into $TORCH_HOME.
"""
import argparse
import json
import os
import random
import time

import numpy as np
from PIL import Image

from fth.det import build_model, check_native_scale, image_tensor, lr_at, target_from_ann
from fth.prep import split_patients


def default_device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_images(prep, ann, keys):
    return {k: np.asarray(Image.open(os.path.join(prep, k)).convert("L")) for k in keys}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--prep", default="data/prep")
    ap.add_argument("--split", default="train")
    ap.add_argument("--root", default="data/camus", help="CAMUS root (for the patient list)")
    ap.add_argument("--patients-first", type=int, default=0, help="0 = all patients")
    ap.add_argument("--fold", type=int, default=None,
                    help="cross-validation: train on the training patients outside fold K "
                         "(position in the training list mod 5 != K; fth.folds)")
    ap.add_argument("--out", default="data/runs/det_A_seed0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--iters", type=int, default=4000)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--momentum", type=float, default=0.9)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--trainable-backbone-layers", type=int, default=3)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--no-pretrained", action="store_true", help="tests only")
    ap.add_argument("--max-images", type=int, default=0, help="smoke tests only")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = default)")
    a = ap.parse_args()
    import torch
    if a.threads:
        torch.set_num_threads(a.threads)
    dev = a.device or default_device()
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    amp = dev.startswith("cuda") and not a.no_amp

    ann = json.load(open(os.path.join(a.prep, f"det_{a.split}.json")))["images"]
    pids = split_patients(a.split, a.root)
    if a.patients_first:
        pids = pids[:a.patients_first]
    if a.fold is not None:
        if a.split != "train" or a.patients_first:
            raise SystemExit("--fold works on the full training split only")
        from fth.folds import fold_split
        pids = fold_split(a.fold, a.root)[0]
    keep = set(pids)
    keys = [k for k, e in ann.items() if e["pid"] in keep]
    if a.max_images:
        keys = keys[:a.max_images]
    if len(keys) < a.bs:
        raise SystemExit(f"only {len(keys)} images for batch size {a.bs}")
    imgs = load_images(a.prep, ann, keys)
    targets = {k: target_from_ann(ann[k]) for k in keys}
    sizes = sorted({(ann[k]["w"], ann[k]["h"]) for k in keys})

    model = build_model(pretrained=not a.no_pretrained,
                        trainable_backbone_layers=a.trainable_backbone_layers).to(dev)
    check_native_scale(model.transform, sizes, device=dev)  # raises if any size is rescaled
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=a.lr, momentum=a.momentum, weight_decay=a.wd)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    rng = np.random.default_rng(a.seed)
    order, pos = rng.permutation(len(keys)), 0
    os.makedirs(a.out, exist_ok=True)
    log, t0, t_last, last_it = [], time.time(), time.time(), 0
    model.train()
    for it in range(a.iters):
        if pos + a.bs > len(order):
            order, pos = rng.permutation(len(keys)), 0
        batch = [keys[i] for i in order[pos:pos + a.bs]]
        pos += a.bs
        lr = lr_at(it, a.lr, a.warmup, a.iters)
        for g in opt.param_groups:
            g["lr"] = lr
        x = [image_tensor(imgs[k]).to(dev) for k in batch]
        y = [{kk: v.to(dev) for kk, v in targets[k].items()} for k in batch]
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
            losses = model(x, y)
            loss = sum(losses.values())
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at iteration {it}: {losses}")
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        if (it + 1) % a.log_every == 0 or it == 0 or it + 1 == a.iters:
            if dev.startswith("cuda"):
                torch.cuda.synchronize()
            now = time.time()
            n_its, last_it = it + 1 - last_it, it + 1
            rec = {"iter": it + 1, "lr": lr, "loss": float(loss.item()),
                   **{k: float(v.item()) for k, v in losses.items()},
                   "elapsed_s": now - t0, "iters_per_s_recent": n_its / max(now - t_last, 1e-9)}
            t_last = now
            log.append(rec)
            print(json.dumps(rec), flush=True)
    train_s = time.time() - t0
    torch.save(model.state_dict(), os.path.join(a.out, "model_last.pt"))
    summ = {"arm": "detector", "split": a.split, "patients": len(pids),
            "patients_first": a.patients_first, "fold": a.fold, "images": len(keys),
            "sizes": sizes,
            "seed": a.seed, "device": dev, "amp": amp, "iters": a.iters, "warmup": a.warmup,
            "lr": a.lr, "momentum": a.momentum, "weight_decay": a.wd, "batch": a.bs,
            "schedule": "linear warmup lr*(it+1)/warmup, then cosine to 0",
            "trainable_backbone_layers": a.trainable_backbone_layers,
            "pretrained": "COCO_V1" if not a.no_pretrained else None,
            "augmentation": "none", "native_scale_checked": True,
            "train_seconds": train_s, "iters_per_s": a.iters / train_s,
            "torch": torch.__version__, "log": log}
    json.dump(summ, open(os.path.join(a.out, "train_log.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in summ.items() if k != "log"}), flush=True)


if __name__ == "__main__":
    main()
