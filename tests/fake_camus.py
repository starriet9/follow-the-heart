"""A tiny synthetic CAMUS-like tree for pipeline tests (no real data needed)."""
import os

import numpy as np


def synthetic_frame(H=400, W=480, theta_deg=0.0, shrink=1.0, seed=0):
    """(img uint8, msk uint8) of a heart-like layout: LV cavity (1), open myocardial shell (2),
    LA (3) below the base, inside a textured ultrasound fan (black outside)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W].astype(float)
    th = np.deg2rad(theta_deg)
    cx, cy = W / 2, 60.0
    dx, dy = xx - cx, yy - cy
    ax_ = np.array([-np.sin(th), np.cos(th)])
    perp = np.array([np.cos(th), np.sin(th)])
    v = dx * ax_[0] + dy * ax_[1]
    u = dx * perp[0] + dy * perp[1]
    a, L, cap, wall = 50.0 * shrink, 200.0, 70.0, 12.0

    def inside(grow):
        aa, cc = a + grow, cap + grow
        top = (v < cap) & ((u / aa) ** 2 + ((v - cap) / cc) ** 2 <= 1)
        body = (v >= cap) & (np.abs(u) <= aa) & (v <= L)
        return top | body
    lv = inside(0)
    shell = inside(wall) & ~lv & (v <= L)
    la = (np.abs(u) <= a) & (v > L) & (v <= L + 80)
    msk = np.zeros((H, W), np.uint8)
    msk[shell] = 2
    msk[lv] = 1
    msk[la] = 3
    fdx, fdy = xx + 0.5 - W / 2, yy + 0.5
    fan = (np.hypot(fdx, fdy) <= H - 5) & (np.abs(np.degrees(np.arctan2(fdx, fdy))) <= 40)
    img = np.full((H, W), 110.0) + rng.normal(0, 20, (H, W))
    img[lv | la] = 25 + rng.normal(0, 8, (H, W))[lv | la]
    img[shell] = 190 + rng.normal(0, 15, (H, W))[shell]
    img = np.where(fan, np.clip(img, 1, 255), 0).astype(np.uint8)
    return img, msk


def _save_nii(arr_hw, path):
    import nibabel as nib
    nib.save(nib.Nifti1Image(np.ascontiguousarray(arr_hw.T).astype(np.float32), np.eye(4)),
             path)


def make_root(base, train, val, test=("patient9999",), size=(400, 480), test_files=False,
              n_seq=6, reverse_pids=(), quality=None, bad_cfg_pids=(), no_la=()):
    """Write database_split lists and NIfTI frames (ED/ES, half-sequences, cfg) for train + val
    patients. Test patients are listed; their files are written only with test_files=True (for
    rehearsals of the test session on synthetic data), otherwise any attempt to open them fails
    loudly. Half-sequences have n_seq frames shrinking from ED to ES; patients in reverse_pids
    are stored ES -> ED (cfg ED = n_seq); patients in bad_cfg_pids get swapped cfg ED/ES indices
    (lv_area_consistent False). quality: optional {pid: ImageQuality}. no_la: (pid, view, phase)
    frames whose expert mask has no LA label (also in the matching half-sequence frame), as on a
    few CAMUS frames. Returns the root."""
    root = os.path.join(str(base), "camus")
    os.makedirs(os.path.join(root, "database_split"))
    for name, L in (("subgroup_training.txt", train), ("subgroup_validation.txt", val),
                    ("subgroup_testing.txt", test)):
        with open(os.path.join(root, "database_split", name), "w") as f:
            f.write("".join(p + "\n" for p in L))
    H, W = size
    pids = list(train) + list(val) + (list(test) if test_files else [])
    for i, pid in enumerate(pids):
        d = os.path.join(root, "database_nifti", pid)
        os.makedirs(d)
        rev = pid in reverse_pids
        for j, view in enumerate(("2CH", "4CH")):
            iq = (quality or {}).get(pid, "Good")
            ed, es = (n_seq, 1) if rev else (1, n_seq)
            if pid in bad_cfg_pids:
                ed, es = es, ed
            with open(os.path.join(d, f"Info_{view}.cfg"), "w") as f:
                f.write(f"ED: {ed}\nES: {es}\nNbFrame: {n_seq}\nSex: F\nAge: 60\n"
                        f"ImageQuality: {iq}\nEF: {50 + i}\nFrameRate: 30\n")
            theta = (-10 + 7 * i + 5 * j) % 30 - 15
            seq_img, seq_msk = [], []
            for t in range(n_seq):
                shrink = 1.0 - 0.15 * t / max(1, n_seq - 1)
                img, msk = synthetic_frame(H, W, theta_deg=theta, shrink=shrink,
                                           seed=100 * i + 10 * j)
                seq_img.append(img)
                seq_msk.append(msk)
            if rev:
                seq_img, seq_msk = seq_img[::-1], seq_msk[::-1]
            for phase, t in (("ED", 0), ("ES", n_seq - 1)):
                tt = (n_seq - 1 - t) if rev else t
                if (pid, view, phase) in no_la:
                    seq_msk[tt] = np.where(seq_msk[tt] == 3, 0, seq_msk[tt]).astype(np.uint8)
                base_ = os.path.join(d, f"{pid}_{view}_{phase}")
                _save_nii(seq_img[tt], base_ + ".nii.gz")
                _save_nii(seq_msk[tt], base_ + "_gt.nii.gz")
            base_ = os.path.join(d, f"{pid}_{view}_half_sequence")
            _save_seq(np.stack(seq_img), base_ + ".nii.gz")
            _save_seq(np.stack(seq_msk), base_ + "_gt.nii.gz")
    return root


def _save_seq(arr_thw, path):
    """(T, H, W) -> NIfTI (W, H, T), the inverse of io.load_half_sequence's transpose."""
    import nibabel as nib
    nib.save(nib.Nifti1Image(np.ascontiguousarray(arr_thw.transpose(2, 1, 0)).astype(np.float32),
                             np.eye(4)), path)
