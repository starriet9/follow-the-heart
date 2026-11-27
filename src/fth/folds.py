"""Cross-validation over the 400 training patients ("precision analysis").

Fold k = the training patients whose 0-based position in database_split/subgroup_training.txt
satisfies position mod 5 == k. Fold models are trained on the other 320 training patients and
predict the 80 held-out patients' clean ED/ES frames. Validation and test patients never enter.

The bootstrap of the pooled out-of-fold analysis resamples patients WITHIN each fold (80 per
fold, with replacement; 2,000 resamples, seed 0), so every resample keeps the fold structure.
The same resample matrix serves every arm, so contrasts are paired.
"""
import functools

import numpy as np

from .io import DEFAULT_ROOT, load_split
from .stats import N_RESAMPLES, SEED, Bootstrap

N_FOLDS = 5


def fold_of_position(pos, n_folds=N_FOLDS):
    return pos % n_folds


def fold_assignment(root=DEFAULT_ROOT, n_folds=N_FOLDS):
    """{pid: fold} for the training patients, in list order."""
    return {p: fold_of_position(i, n_folds) for i, p in enumerate(load_split(root)["train"])}


def fold_split(k, root=DEFAULT_ROOT, n_folds=N_FOLDS):
    """(training-fold patients, held-out patients) of fold k, each in list order."""
    if not 0 <= k < n_folds:
        raise ValueError(f"fold must be 0..{n_folds - 1}")
    pids = load_split(root)["train"]
    held = [p for i, p in enumerate(pids) if fold_of_position(i, n_folds) == k]
    train = [p for i, p in enumerate(pids) if fold_of_position(i, n_folds) != k]
    return train, held


@functools.lru_cache(maxsize=8)
def _strat_matrices(strata, n_resamples, seed):
    """strata: tuple of stratum labels per patient. Patients are drawn with replacement within
    their stratum, as many as the stratum holds."""
    rng = np.random.default_rng(seed)
    strata = np.asarray(strata)
    n = len(strata)
    idx = np.empty((n_resamples, n), dtype=int)
    for s in np.unique(strata):
        members = np.nonzero(strata == s)[0]
        draws = rng.integers(0, len(members), size=(n_resamples, len(members)))
        idx[:, members] = members[draws]
    counts = np.zeros((n_resamples, n), dtype=float)
    np.add.at(counts, (np.repeat(np.arange(n_resamples), n), idx.ravel()), 1.0)
    idx.setflags(write=False)
    counts.setflags(write=False)
    return idx, counts


class StratifiedBootstrap(Bootstrap):
    """Bootstrap (fth.stats) whose resamples draw patients within strata (folds)."""

    def __init__(self, patients, strata, n_resamples=N_RESAMPLES, seed=SEED):
        self.patients = list(patients)
        if len(strata) != len(self.patients):
            raise ValueError("one stratum per patient")
        self.strata = np.asarray(strata)
        self.pindex = {p: i for i, p in enumerate(self.patients)}
        self.n = len(self.patients)
        self.n_resamples = n_resamples
        self.seed = seed
        self.idx, self.counts = _strat_matrices(tuple(self.strata.tolist()), n_resamples, seed)
