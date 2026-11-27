"""follow-the-heart (fth): shared library for box grounding on CAMUS echocardiography.

Conventions (used by every module)
- Frames are in display orientation: the NIfTI array is transposed so rows = depth (apex at
  the top) and cols = width. Shape (H, W). No left-right flip.
- Mask labels: 1 = LV cavity, 2 = LV myocardium, 3 = LA.
- Boxes are [x1, y1, x2, y2] in continuous pixel coordinates; x2 = last column + 1 and
  y2 = last row + 1. Normalized boxes divide x by W and y by H.
- VLM input size: long side 560, aspect kept, both sides multiples of 28 (see sizing.vlm_size).
- The CAMUS test split is sealed: io.load_split() never returns it unless FTH_UNSEAL_TEST=1.
"""

__version__ = "0.1.0"

LABELS = {"lv": 1, "myo": 2, "la": 3}
VIEWS = ("2CH", "4CH")
PHASES = ("ED", "ES")
