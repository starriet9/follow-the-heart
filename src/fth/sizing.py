"""VLM input sizing: long side 560, aspect kept, both sides multiples of 28."""

VLM_LONG = 560
PATCH = 28


def vlm_size(W, H, long_side=VLM_LONG):
    """Target (W', H'): the long side becomes `long_side`, the short side is rounded to the
    nearest multiple of 28 (at least 28)."""
    if W >= H:
        w = long_side
        h = max(PATCH, int(round(H * long_side / W / PATCH)) * PATCH)
    else:
        h = long_side
        w = max(PATCH, int(round(W * long_side / H / PATCH)) * PATCH)
    return w, h


def box_to_vlm(box, W, H, long_side=VLM_LONG):
    """Map a box from original pixels (W x H) to VLM-size pixels (per-axis scaling)."""
    if box is None:
        return None
    w, h = vlm_size(W, H, long_side)
    sx, sy = w / W, h / H
    return [box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy]


def box_from_vlm(box, W, H, long_side=VLM_LONG):
    """Inverse of box_to_vlm."""
    if box is None:
        return None
    w, h = vlm_size(W, H, long_side)
    sx, sy = W / w, H / h
    return [box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy]
