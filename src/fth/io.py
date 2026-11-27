"""CAMUS data access with a sealed test split.

All patient iteration must go through load_split(). Every loader checks that the patient is
in the training or validation list, so a test patient's files cannot be opened by accident.
The test list itself is only read when FTH_UNSEAL_TEST=1 is set in the environment.
"""
import functools
import os

import numpy as np

DEFAULT_ROOT = "data/camus"
UNSEAL_ENV = "FTH_UNSEAL_TEST"
_SPLIT_FILES = {"train": "subgroup_training.txt", "val": "subgroup_validation.txt",
                "test": "subgroup_testing.txt"}


class SealedSplitError(PermissionError):
    """Raised when sealed test-split data is requested without FTH_UNSEAL_TEST=1."""


def _unsealed():
    return os.environ.get(UNSEAL_ENV, "") == "1"


def _read_list(root, key):
    with open(os.path.join(root, "database_split", _SPLIT_FILES[key])) as f:
        return [ln.strip() for ln in f if ln.strip()]


def load_split(root=DEFAULT_ROOT, include_test=False):
    """Return {'train': [pid, ...], 'val': [...]} in file order.

    include_test=True adds 'test' but raises SealedSplitError unless FTH_UNSEAL_TEST=1.
    """
    if include_test and not _unsealed():
        raise SealedSplitError("the CAMUS test split is sealed; set FTH_UNSEAL_TEST=1 only for "
                               "the single pre-specified test run")
    out = {k: _read_list(root, k) for k in ("train", "val")}
    if include_test:
        out["test"] = _read_list(root, "test")
    return out


@functools.lru_cache(maxsize=8)
def _allowed(root):
    sp = load_split(root)
    return frozenset(sp["train"]) | frozenset(sp["val"])


def check_patient(root, pid):
    """Raise SealedSplitError unless pid is in train/val (or the seal is lifted)."""
    if _unsealed():
        return
    if pid not in _allowed(os.path.abspath(root)):
        raise SealedSplitError(f"{pid} is not in the training/validation lists; refusing to load")


def _pdir(root, pid):
    check_patient(root, pid)
    return os.path.join(root, "database_nifti", pid)


def read_cfg(path):
    """Parse a CAMUS Info_*.cfg file into a dict of strings (no split check: pass a path)."""
    d = {}
    with open(path) as f:
        for ln in f:
            if ":" in ln:
                k, v = ln.split(":", 1)
                d[k.strip()] = v.strip()
    return d


def load_cfg(root, pid, view):
    """Read Info_<view>.cfg of a train/val patient."""
    return read_cfg(os.path.join(_pdir(root, pid), f"Info_{view}.cfg"))


def _nii(path):
    import nibabel as nib
    return np.asarray(nib.load(path).dataobj)


def _to_img(a):
    return np.clip(np.rint(a), 0, 255).astype(np.uint8)


def load_frame(root, pid, view, phase, want_img=True):
    """Return (img, msk) for the _ED or _ES frame in display orientation, shape (H, W).

    img is uint8 (None if want_img=False); msk is uint8 with labels 0..3.
    """
    base = os.path.join(_pdir(root, pid), f"{pid}_{view}_{phase}")
    msk = np.rint(_nii(base + "_gt.nii.gz")).astype(np.uint8).T
    img = _to_img(_nii(base + ".nii.gz")).T if want_img else None
    return img, msk


def load_pixel_spacing(root, pid, view, phase="ED"):
    """Pixel spacing (sx, sy) in mm of the _ED/_ES frame, in display orientation.

    sx is the spacing along image columns (x, NIfTI axis 0), sy along rows (y, depth, NIfTI
    axis 1). Only the header is read.
    """
    import nibabel as nib
    base = os.path.join(_pdir(root, pid), f"{pid}_{view}_{phase}")
    z = nib.load(base + ".nii.gz").header.get_zooms()
    return float(z[0]), float(z[1])


def load_half_sequence(root, pid, view, want_img=True):
    """Return the half-sequence of a train/val patient.

    Returns dict with
      frames: (T, H, W) uint8 or None, masks: (T, H, W) uint8,
      ed_idx, es_idx: 0-based indices from the cfg (ED/ES fields are 1-based there),
      ed_first: True if ED is stored before ES (some sequences are stored ES -> ED),
      n_frames: T,
      lv_area_consistent: True if the LV-cavity area at ed_idx is larger than at es_idx.
    Direction must always be taken from ed_idx/es_idx, never from frame order. In train+val one
    sequence (patient0185 2CH) has lv_area_consistent=False: its cfg says ES=1, ED=11 but the
    stored frames run ED -> ES (frame 0 matches the _ED mask); callers must handle it.
    """
    d = _pdir(root, pid)
    cfg = load_cfg(root, pid, view)
    base = os.path.join(d, f"{pid}_{view}_half_sequence")
    masks = np.rint(_nii(base + "_gt.nii.gz")).astype(np.uint8).transpose(2, 1, 0)
    frames = _to_img(_nii(base + ".nii.gz")).transpose(2, 1, 0) if want_img else None
    ed, es = int(cfg["ED"]) - 1, int(cfg["ES"]) - 1
    T = masks.shape[0]
    if not (0 <= ed < T and 0 <= es < T):
        raise ValueError(f"{pid} {view}: cfg ED/ES {ed + 1}/{es + 1} outside 1..{T}")
    lv_ed, lv_es = int((masks[ed] == 1).sum()), int((masks[es] == 1).sum())
    return {"frames": frames, "masks": masks, "ed_idx": ed, "es_idx": es, "ed_first": ed < es,
            "n_frames": T, "cfg": cfg, "lv_area_consistent": lv_ed > lv_es}


def iter_frames(root=DEFAULT_ROOT, splits=("train", "val"), views=("2CH", "4CH"),
                phases=("ED", "ES")):
    """Yield (split, pid, view, phase) for train/val in list order (test is never included)."""
    if "test" in splits:
        raise SealedSplitError("iter_frames does not iterate the test split")
    sp = load_split(root)
    for k in splits:
        for pid in sp[k]:
            for v in views:
                for ph in phases:
                    yield k, pid, v, ph
