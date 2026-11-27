"""Ultrasound sector mask (the imaged fan) estimated from one frame."""
import numpy as np
from scipy import ndimage as ndi


def sector_mask(img):
    """Convex hull of the non-zero pixels after a small opening (removes isolated specks)."""
    from skimage.morphology import convex_hull_image
    nz = ndi.binary_opening(img > 0, structure=np.ones((3, 3), bool), iterations=2)
    return convex_hull_image(nz)


def frac_box_outside(box, sector):
    """Fraction of the (image-clipped) box area that lies outside the sector."""
    if box is None:
        return float("nan")
    H, W = sector.shape
    x1, y1 = max(0, int(np.floor(box[0]))), max(0, int(np.floor(box[1])))
    x2, y2 = min(W, int(np.ceil(box[2]))), min(H, int(np.ceil(box[3])))
    if x2 <= x1 or y2 <= y1:
        return float("nan")
    return float(1.0 - sector[y1:y2, x1:x2].mean())
