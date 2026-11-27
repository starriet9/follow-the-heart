"""Faster R-CNN detector arm: model, input/target plumbing, schedule, per-class top box.

Recipe (PRESPEC section 1): torchvision fasterrcnn_resnet50_fpn with COCO weights, box predictor
replaced for 5 classes (background + lv, la, wall_l, wall_r), min_size = max_size = 560 so the
VLM-size images (long side 560) are fed at native scale, grayscale replicated to 3 channels,
torchvision's default normalization, no flip and no other augmentation.
Schedule: SGD momentum 0.9, lr 0.01, weight decay 1e-4, batch 8, 4,000 iterations; linear warmup
over the first 500 iterations (lr * (it + 1) / 500), then cosine decay from lr to 0 over the
remaining 3,500 iterations (lr * 0.5 * (1 + cos(pi * (it - 500) / 3500))).
Inference: score threshold 0 and up to 1,000 detections per image, so every candidate that
survives torchvision's per-class NMS is considered; per class the top-scoring box is kept.
"""
import math

import numpy as np

from .prep import DET_CLASS, DET_STRUCT

NUM_CLASSES = 1 + len(DET_CLASS)
INPUT_SIZE = 560


def build_model(pretrained=True, trainable_backbone_layers=3, size=INPUT_SIZE):
    """Faster R-CNN R50-FPN built as torchvision's fasterrcnn_resnet50_fpn(weights=COCO_V1) does
    (frozen batch norm with eps 0, `trainable_backbone_layers` of the ResNet trainable), then the
    box predictor replaced for NUM_CLASSES. pretrained=False gives the identical architecture
    without downloading weights (used to load a trained checkpoint for inference)."""
    from torchvision.models.detection._utils import overwrite_eps
    from torchvision.models.detection.backbone_utils import _resnet_fpn_extractor
    from torchvision.models.detection.faster_rcnn import (FasterRCNN, FastRCNNPredictor,
                                                          FasterRCNN_ResNet50_FPN_Weights)
    from torchvision.models.resnet import resnet50
    from torchvision.ops import misc as misc_nn_ops
    backbone = resnet50(weights=None, norm_layer=misc_nn_ops.FrozenBatchNorm2d)
    backbone = _resnet_fpn_extractor(backbone, trainable_backbone_layers)
    model = FasterRCNN(backbone, num_classes=91, min_size=size, max_size=size)
    if pretrained:
        w = FasterRCNN_ResNet50_FPN_Weights.COCO_V1
        model.load_state_dict(w.get_state_dict(progress=True, check_hash=True))
    overwrite_eps(model, 0.0)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, NUM_CLASSES)
    return model


def set_inference_params(model, score_thresh=0.0, detections_per_img=1000):
    model.roi_heads.score_thresh = score_thresh
    model.roi_heads.detections_per_img = detections_per_img


def image_tensor(img_u8):
    """(H, W) uint8 grayscale -> (3, H, W) float32 in [0, 1] (channel replicated)."""
    import torch
    t = torch.from_numpy(np.array(img_u8, dtype=np.uint8, copy=True)).float().div_(255.0)
    return t.unsqueeze(0).expand(3, -1, -1).contiguous()


def target_from_ann(entry):
    """det_<split>.json entry -> torchvision target {'boxes': (N, 4) float32, 'labels': (N,)}."""
    import torch
    boxes = torch.tensor(entry["boxes"], dtype=torch.float32).reshape(-1, 4)
    labels = torch.tensor(entry["labels"], dtype=torch.int64)
    return {"boxes": boxes, "labels": labels}


def lr_at(it, base_lr=0.01, warmup=500, total=4000):
    """Learning rate of iteration `it` (0-based): linear warmup, then cosine to 0."""
    if it < warmup:
        return base_lr * (it + 1) / warmup
    span = max(1, total - warmup)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * min(it - warmup, span) / span))


def top_per_class(output, w, h):
    """torchvision output dict for one image -> {struct: (box_norm, score) | None}.
    The box is normalized by the image width w and height h of the network input."""
    boxes = output["boxes"].detach().float().cpu().numpy()
    scores = output["scores"].detach().float().cpu().numpy()
    labels = output["labels"].detach().cpu().numpy()
    out = {}
    for c, s in DET_STRUCT.items():
        sel = np.nonzero(labels == c)[0]
        if len(sel) == 0:
            out[s] = None
            continue
        i = sel[int(np.argmax(scores[sel]))]
        b = boxes[i]
        out[s] = ([float(b[0]) / w, float(b[1]) / h, float(b[2]) / w, float(b[3]) / h],
                  float(scores[i]))
    return out


def check_native_scale(transform, sizes, device="cpu"):
    """Assert that the model transform neither rescales nor resamples images of these (w, h)
    sizes: the transformed image (before batch padding) equals the normalized input exactly up to
    float rounding and has the same size. Returns the list of checked sizes."""
    import torch
    g = torch.Generator().manual_seed(0)
    for w, h in sizes:
        x = torch.rand(3, h, w, generator=g).to(device)
        il, _ = transform([x])
        hh, ww = il.image_sizes[0]
        if (hh, ww) != (h, w):
            raise AssertionError(f"transform resized {w}x{h} to {ww}x{hh}")
        mean = torch.tensor(transform.image_mean, device=device)[:, None, None]
        std = torch.tensor(transform.image_std, device=device)[:, None, None]
        got = il.tensors[0, :, :h, :w]
        if not torch.allclose(got, (x - mean) / std, atol=1e-5):
            raise AssertionError(f"transform resampled pixels of a {w}x{h} image")
    return list(sizes)
