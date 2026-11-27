"""Patient-level paired cluster bootstrap.

Design
- One resample matrix per (patient list, n_resamples): rows are resamples, entries are patient
  indices drawn with replacement. It is drawn with its own np.random.default_rng(seed) (seed 0)
  and cached, so every statistic, every model and every contrast sees the same resamples, and
  two runs give identical results.
- Most statistics are functions of sums over patients. Each such statistic is given as a
  per-patient matrix of sufficient statistics X (n_patients x k) and a vectorized function f of
  the summed row(s). The resampled sums are counts @ X, where counts[b, p] is the number of
  times patient p was drawn in resample b. The point estimate is f(X.sum(0)).
- Statistics that are not sums (Spearman correlation) are bootstrapped over items with the same
  index matrix (boot_items).
- Intervals are percentile 95% intervals over the resamples whose value is finite; the number of
  non-finite resamples is reported.
"""
import functools

import numpy as np

N_RESAMPLES = 2000
SEED = 0


@functools.lru_cache(maxsize=16)
def _matrices(n_patients, n_resamples, seed):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_patients, size=(n_resamples, n_patients))
    counts = np.zeros((n_resamples, n_patients), dtype=float)
    np.add.at(counts, (np.repeat(np.arange(n_resamples), n_patients), idx.ravel()), 1.0)
    idx.setflags(write=False)
    counts.setflags(write=False)
    return idx, counts


class Bootstrap:
    """Resampling plan for one ordered list of patients (one split)."""

    def __init__(self, patients, n_resamples=N_RESAMPLES, seed=SEED):
        self.patients = list(patients)
        self.pindex = {p: i for i, p in enumerate(self.patients)}
        self.n = len(self.patients)
        self.n_resamples = n_resamples
        self.seed = seed
        self.idx, self.counts = _matrices(self.n, n_resamples, seed)

    # -------------------------------------------------------------- sufficient statistics
    def per_patient(self, pidx, values):
        """Sum item rows `values` (n_items x k, or n_items) into a (n_patients x k) matrix."""
        v = np.asarray(values, dtype=float)
        if v.ndim == 1:
            v = v[:, None]
        X = np.zeros((self.n,) + v.shape[1:], dtype=float)
        np.add.at(X, np.asarray(pidx, dtype=int), v)
        return X

    def sums(self, X):
        """(point_sum, resampled_sums): X.sum(0) and counts @ X (keeps trailing dims)."""
        X = np.asarray(X, dtype=float)
        flat = X.reshape(self.n, -1)
        rs = (self.counts @ flat).reshape((self.n_resamples,) + X.shape[1:])
        return X.sum(0), rs

    def stat(self, X, f):
        """Point estimate and resampled values of f(sum of X over resampled patients)."""
        ps, rs = self.sums(X)
        with np.errstate(divide="ignore", invalid="ignore"):
            return float(f(ps[None])[0]), np.asarray(f(rs), dtype=float)

    def boot(self, X, f):
        est, vals = self.stat(X, f)
        return summarize(est, vals)

    def boot_diff(self, XA, fA, XB, fB):
        """Paired contrast f_A - f_B on the same resamples."""
        ea, va = self.stat(XA, fA)
        eb, vb = self.stat(XB, fB)
        return summarize(ea - eb, va - vb)

    def boot_items(self, item_pidx, f, arrays):
        """Bootstrap a non-additive statistic f(*arrays_subset) over items grouped by patient.

        item_pidx: patient index per item; arrays: item-aligned 1-D arrays. Returns (est, vals).
        """
        item_pidx = np.asarray(item_pidx, dtype=int)
        arrays = [np.asarray(a, dtype=float) for a in arrays]
        groups = [np.nonzero(item_pidx == p)[0] for p in range(self.n)]
        est = _safe(f, *arrays)
        vals = np.empty(self.n_resamples)
        for b in range(self.n_resamples):
            sel = np.concatenate([groups[p] for p in self.idx[b]])
            vals[b] = _safe(f, *[a[sel] for a in arrays])
        return est, vals

    def boot_items_summary(self, item_pidx, f, arrays):
        return summarize(*self.boot_items(item_pidx, f, arrays))


def _safe(f, *a):
    with np.errstate(divide="ignore", invalid="ignore"):
        try:
            return float(f(*a))
        except (ValueError, FloatingPointError, ZeroDivisionError):
            return float("nan")


def summarize(est, vals):
    vals = np.asarray(vals, dtype=float)
    ok = np.isfinite(vals)
    if ok.any():
        lo, hi = np.percentile(vals[ok], [2.5, 97.5])
        lo, hi = float(lo), float(hi)
    else:
        lo = hi = float("nan")
    return {"est": float(est), "ci": [lo, hi], "n_resamples_nonfinite": int((~ok).sum()),
            "excludes_0": bool(np.isfinite(lo) and (lo > 0 or hi < 0))}


# -------------------------------------------------------------- vectorized statistic functions
# Each takes summed sufficient statistics with the statistic axis last: shape (..., k).

def f_mean(s):
    """X columns: [sum, n]."""
    return s[..., 0] / s[..., 1]


def f_ratio(s):
    """X columns: [numerator, denominator]."""
    return s[..., 0] / s[..., 1]


def f_pearson(s):
    """X columns: [n, sx, sy, sxx, syy, sxy]."""
    n, sx, sy, sxx, syy, sxy = (s[..., i] for i in range(6))
    cov = sxy - sx * sy / n
    vx = sxx - sx * sx / n
    vy = syy - sy * sy / n
    return cov / np.sqrt(vx * vy)


def pearson_columns(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    return np.stack([np.ones_like(x), x, y, x * x, y * y, x * y], axis=1)


def f_skill(s):
    """X columns: [sum_obs, sum_prior, n]: (obs - prior) / (1 - prior) on means."""
    o, p = s[..., 0] / s[..., 2], s[..., 1] / s[..., 2]
    return (o - p) / (1 - p)


def spearman(x, y):
    from scipy.stats import rankdata
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3:
        return float("nan")
    rx, ry = rankdata(x), rankdata(y)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    den = np.sqrt((rx * rx).sum() * (ry * ry).sum())
    return float((rx * ry).sum() / den) if den > 0 else float("nan")


def pearson(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 2:
        return float("nan")
    x, y = x - x.mean(), y - y.mean()
    den = np.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / den) if den > 0 else float("nan")
