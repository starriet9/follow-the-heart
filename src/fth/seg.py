"""U-Net arm: network, augmentation and loss (ported from the validation pilot) and the
"label map -> boxes" path.

Recipe (PRESPEC section 1): 5 levels, base width 32, input 288 x 384 (image resized bilinear,
mask nearest), intensities / 255, cross-entropy + soft Dice (mean over the 3 foreground labels),
affine augmentation (scale 0.9-1.1, rotation +-0.09 rad, translation +-0.08 of the half-size in
normalized grid units) and gamma 0.7-1.4, AdamW lr 1e-3 weight decay 1e-4 with a one-cycle
schedule (10% warmup), 4,000 steps, batch 16, bfloat16 autocast on CUDA.

Boxes from a predicted label map (288 x 384): the map is resized to the original image size
(nearest). LV and LA: tight box of the largest 4-connected component of the label. Walls: the
reference construction fth.walls.wall_segments applied to the resized map in which LV and LA
are reduced to those largest components (stray specks would otherwise move the apex / base
points); a segment that does not exist gives None ('none' in the prediction file).
Boxes are normalized by the original width and height.
"""
import numpy as np
from scipy import ndimage as ndi

from .boxes import norm_box, tight_box
from .walls import wall_segments

N_CLASSES = 4  # background, LV, myocardium, LA
LABEL_OF = {"lv": 1, "myo": 2, "la": 3}


def build_unet(nc=N_CLASSES, base=32):
    import torch
    import torch.nn as nn

    def blk(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o),
                             nn.ReLU(inplace=True), nn.Conv2d(o, o, 3, padding=1, bias=False),
                             nn.BatchNorm2d(o), nn.ReLU(inplace=True))

    class UNet(nn.Module):
        def __init__(self):
            super().__init__()
            c = [base, base * 2, base * 4, base * 8, base * 16]
            self.enc = nn.ModuleList([blk(1, c[0])] + [blk(c[i], c[i + 1]) for i in range(4)])
            self.pool = nn.MaxPool2d(2)
            self.up = nn.ModuleList([nn.ConvTranspose2d(c[i + 1], c[i], 2, stride=2)
                                     for i in range(4)])
            self.dec = nn.ModuleList([blk(c[i] * 2, c[i]) for i in range(4)])
            self.head = nn.Conv2d(c[0], nc, 1)

        def forward(self, x):
            skips = []
            for i, e in enumerate(self.enc):
                x = e(x if i == 0 else self.pool(x))
                skips.append(x)
            x = skips.pop()
            for i in reversed(range(4)):
                x = self.up[i](x)
                x = self.dec[i](torch.cat([x, skips.pop()], 1))
            return self.head(x)

    return UNet()


def augment(x, y):
    """Random affine (same for image and mask) + gamma. x: (B,1,H,W) in [0,1]; y: (B,H,W)."""
    import torch
    import torch.nn.functional as F
    dev, B = x.device, x.shape[0]
    s = torch.empty(B, device=dev).uniform_(0.9, 1.1)
    r = torch.empty(B, device=dev).uniform_(-0.09, 0.09)
    tx = torch.empty(B, device=dev).uniform_(-0.08, 0.08)
    ty = torch.empty(B, device=dev).uniform_(-0.08, 0.08)
    th = torch.stack([torch.stack([torch.cos(r) / s, -torch.sin(r) / s, tx], 1),
                      torch.stack([torch.sin(r) / s, torch.cos(r) / s, ty], 1)], 1)
    g = F.affine_grid(th, x.shape, align_corners=False)
    x = F.grid_sample(x, g, mode="bilinear", padding_mode="zeros", align_corners=False)
    y = F.grid_sample(y.unsqueeze(1).float(), g, mode="nearest", padding_mode="zeros",
                      align_corners=False).squeeze(1).long()
    gamma = torch.empty(B, 1, 1, 1, device=dev).uniform_(0.7, 1.4)
    x = x.clamp(0, 1) ** gamma
    return x, y


def loss_fn(logits, y, nc=N_CLASSES):
    """Cross-entropy + (1 - soft Dice) averaged over the foreground labels (batch-pooled)."""
    import torch.nn.functional as F
    ce = F.cross_entropy(logits, y)
    p = logits.softmax(1)
    oh = F.one_hot(y, nc).permute(0, 3, 1, 2).float()
    inter = (p * oh).sum((0, 2, 3))
    dice = 1 - (2 * inter + 1) / (p.sum((0, 2, 3)) + oh.sum((0, 2, 3)) + 1)
    return ce + dice[1:].mean()


def upsample_labels(lab, W, H):
    """Resize a label map to (H, W) with nearest-neighbor sampling (PIL, as the downsampling)."""
    from PIL import Image
    return np.asarray(Image.fromarray(lab.astype(np.uint8)).resize((int(W), int(H)),
                                                                   Image.NEAREST))


def largest_cc(sel):
    """Largest 4-connected component of a boolean mask (the mask itself if <= 1 component)."""
    cc, n = ndi.label(sel)
    if n <= 1:
        return sel
    sizes = ndi.sum(sel, cc, range(1, n + 1))
    return cc == (1 + int(np.argmax(sizes)))


def label_map_to_boxes(lab_full):
    """Boxes in pixels of a full-size label map: {'lv', 'la', 'wall_l', 'wall_r'} (None if
    absent / not constructible)."""
    lv, la = largest_cc(lab_full == 1), largest_cc(lab_full == 3)
    out = {"lv": tight_box(lv), "la": tight_box(la)}
    clean = np.where((lab_full == 1) | (lab_full == 3), 0, lab_full).astype(np.uint8)
    clean[lv] = 1
    clean[la] = 3
    ws = wall_segments(clean)
    for sd in ("wall_l", "wall_r"):
        out[sd] = ws[sd]["box"] if ws[sd]["exists"] else None
    return out


def seg_to_boxes_norm(lab_seg, W, H):
    """288 x 384 label map -> normalized boxes of the original W x H frame."""
    full = upsample_labels(lab_seg, W, H)
    return {k: norm_box(b, W, H) for k, b in label_map_to_boxes(full).items()}


def dice_per_label(pred, gt, labels=(("lv", 1), ("myo", 2), ("la", 3))):
    """Mean over frames of the per-frame Dice for each label. pred, gt: (N, H, W)."""
    out = {}
    for s, lab in labels:
        d = []
        for p, g in zip(pred, gt):
            p_, g_ = p == lab, g == lab
            d.append(2 * (p_ & g_).sum() / max(1, p_.sum() + g_.sum()))
        out[s] = float(np.mean(d))
    return out
