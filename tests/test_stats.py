import numpy as np
import pytest

from fth import metrics as M
from fth import stats as S


def _patients(n):
    return [f"p{i:03d}" for i in range(n)]


def test_resample_matrix_is_deterministic_and_seed0():
    S._matrices.cache_clear()
    b1 = S.Bootstrap(_patients(30), n_resamples=500)
    idx1 = b1.idx.copy()
    S._matrices.cache_clear()
    b2 = S.Bootstrap(_patients(30), n_resamples=500)
    assert np.array_equal(idx1, b2.idx)
    ref = np.random.default_rng(0).integers(0, 30, size=(500, 30))
    assert np.array_equal(idx1, ref)
    # counts agree with the index matrix
    for b in (0, 17, 499):
        assert np.array_equal(b2.counts[b], np.bincount(idx1[b], minlength=30))


def test_bootstrap_results_identical_between_runs():
    rng = np.random.default_rng(5)
    pi = rng.integers(0, 25, 300)
    v = rng.random(300)
    out = []
    for _ in range(2):
        S._matrices.cache_clear()
        B = S.Bootstrap(_patients(25), n_resamples=400)
        X = B.per_patient(pi, np.stack([v, np.ones_like(v)], 1))
        out.append((B.boot(X, S.f_mean), B.boot_items_summary(pi, S.spearman, [v, v ** 2])))
    assert out[0] == out[1]


def test_point_estimate_and_resampled_mean_match_direct():
    rng = np.random.default_rng(1)
    pi = rng.integers(0, 10, 80)
    v = rng.random(80)
    B = S.Bootstrap(_patients(10), n_resamples=50)
    X = B.per_patient(pi, np.stack([v, np.ones_like(v)], 1))
    est, vals = B.stat(X, S.f_mean)
    assert est == pytest.approx(v.mean())
    for b in (0, 9, 49):
        sel = np.concatenate([np.nonzero(pi == p)[0] for p in B.idx[b]])
        assert vals[b] == pytest.approx(v[sel].mean())


def test_self_contrast_is_zero_with_zero_width_ci():
    rng = np.random.default_rng(2)
    pi = rng.integers(0, 12, 100)
    v = rng.random(100)
    B = S.Bootstrap(_patients(12), n_resamples=300)
    X = B.per_patient(pi, np.stack([v, np.ones_like(v)], 1))
    r = B.boot_diff(X, S.f_mean, X, S.f_mean)
    assert r["est"] == 0.0 and r["ci"] == [0.0, 0.0] and not r["excludes_0"]


def test_pearson_sufficient_statistics():
    rng = np.random.default_rng(3)
    x = rng.normal(size=60)
    y = 0.5 * x + rng.normal(size=60)
    B = S.Bootstrap(_patients(20), n_resamples=10)
    pi = np.arange(60) % 20
    r = B.boot(B.per_patient(pi, S.pearson_columns(x, y)), S.f_pearson)
    assert r["est"] == pytest.approx(np.corrcoef(x, y)[0, 1])
    assert S.pearson(x, y) == pytest.approx(np.corrcoef(x, y)[0, 1])


def test_centering_recomputed_in_each_resample():
    """Vectorized centered R on resampled sums equals the direct computation on the resample."""
    rng = np.random.default_rng(4)
    n_pat = 15
    pi = np.repeat(np.arange(n_pat), 2)              # two views per patient
    vi = np.tile([0, 1], n_pat)
    dt = rng.normal(size=(2 * n_pat, 4)) + np.array([0.0, 0.05, 0.0, -0.1])
    dp = 0.6 * dt + 0.2 * rng.normal(size=dt.shape)
    B = S.Bootstrap(_patients(n_pat), n_resamples=40)
    cols = M.r_columns(dp, dt)
    full = np.zeros((len(pi), 2, 4, 5))
    full[np.arange(len(pi)), vi] = cols
    X = B.per_patient(pi, full.reshape(len(pi), 8, 5))
    for centered in (False, True):
        est, vals = B.stat(X, M.make_f_r(centered))
        direct = M.r_centered(dp, dt, vi) if centered else M.r_uncentered(dp, dt)
        assert est == pytest.approx(direct)
        for b in (0, 13, 39):
            sel = np.concatenate([np.nonzero(pi == p)[0] for p in B.idx[b]])
            d = M.r_centered(dp[sel], dt[sel], vi[sel]) if centered else \
                M.r_uncentered(dp[sel], dt[sel])
            assert vals[b] == pytest.approx(d)
    # per-edge values through the group mask
    edge_of_group = np.tile(np.arange(4), 2)
    for e in range(4):
        est, _ = B.stat(X, M.make_f_r(True, edge_of_group == e))
        assert est == pytest.approx(M.r_centered(dp[:, [e]], dt[:, [e]], vi))


def test_summarize_ignores_nonfinite_and_counts_them():
    r = S.summarize(1.0, np.array([0.0, 1.0, 2.0, np.nan]))
    assert r["n_resamples_nonfinite"] == 1
    assert r["ci"] == [pytest.approx(0.05), pytest.approx(1.95)]


def test_spearman_known():
    assert S.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert S.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert np.isnan(S.spearman([1, 2, 3], [5, 5, 5]))
