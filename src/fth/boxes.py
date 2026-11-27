"""Box utilities. Boxes are [x1, y1, x2, y2], continuous pixel coordinates, x2 = last col + 1."""
import math

import numpy as np


def tight_box(mask_bool):
    """Tight box of the True pixels, or None if the mask is empty."""
    ys, xs = np.nonzero(mask_bool)
    if len(xs) == 0:
        return None
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]


def norm_box(b, W, H):
    return None if b is None else [b[0] / W, b[1] / H, b[2] / W, b[3] / H]


def denorm_box(b, W, H):
    return None if b is None else [b[0] * W, b[1] * H, b[2] * W, b[3] * H]


def box_area(b):
    return 0.0 if b is None else max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def box_center(b):
    return ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)


def iou(a, b):
    """Intersection over union; 0.0 if either box is None or the union is empty."""
    if a is None or b is None:
        return 0.0
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = box_area(a) + box_area(b) - inter
    return inter / ua if ua > 0 else 0.0


def center_in_box(box, ref_box):
    """True if the center of `box` lies inside `ref_box` (half-open [x1, x2) x [y1, y2))."""
    if box is None or ref_box is None:
        return False
    cx, cy = box_center(box)
    return bool(ref_box[0] <= cx < ref_box[2] and ref_box[1] <= cy < ref_box[3])


def center_in_mask_and_fraction(box, mask_bool):
    """EchoLens-style wall scoring of a predicted box against an expert mask.

    Returns (center_in, fraction):
      center_in: 1.0 if the pixel containing the box center is on the mask, else 0.0.
      fraction: fraction of the box area (clipped to the image, on the pixel grid) that lies on
        the mask; 0.0 for None or an empty clipped box.
    """
    if box is None:
        return 0.0, 0.0
    H, W = mask_bool.shape
    cx, cy = box_center(box)
    px, py = math.floor(cx), math.floor(cy)
    cin = float(0 <= px < W and 0 <= py < H and bool(mask_bool[py, px]))
    x1, y1 = int(max(0, math.floor(box[0]))), int(max(0, math.floor(box[1])))
    x2, y2 = int(min(W, math.ceil(box[2]))), int(min(H, math.ceil(box[3])))
    if x2 <= x1 or y2 <= y1:
        return cin, 0.0
    return cin, float(mask_bool[y1:y2, x1:x2].mean())


def scale_box_about(box, center, s):
    """Scale a box by s about a center point (cx, cy)."""
    cx, cy = center
    return [cx + (box[0] - cx) * s, cy + (box[1] - cy) * s,
            cx + (box[2] - cx) * s, cy + (box[3] - cy) * s]
