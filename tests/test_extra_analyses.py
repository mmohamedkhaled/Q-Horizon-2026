"""Checks for the pre-registered extra analyses (docs/preregistration_extra.md)."""

import numpy as np
import pandas as pd
import pytest

from experiments.kernel_geometry import (geometric_difference, model_complexity, normalise,
                                         train_mse)
from experiments.significance import corrected_test, holm


def _kernel(seed=0, n=30):
    X = np.random.default_rng(seed).normal(size=(n, 3))
    return normalise(np.exp(-0.5 * ((X[:, None] - X[None]) ** 2).sum(-1)))


def test_geometric_difference_of_a_kernel_with_itself_is_at_most_one():
    K = _kernel()
    for lam in (1e-3, 1e-2, 1e-1):
        assert geometric_difference(K, K, lam) <= 1.0 + 1e-9


def test_degenerate_classical_kernel_looks_close_but_cannot_fit():
    K_q = _kernel(0)
    K_c = normalise(np.ones_like(K_q) + 1e-6 * np.eye(len(K_q)))  # nearly rank one
    assert geometric_difference(K_c, K_q, 1e-2) < 1.0  # misleadingly 'close'
    # ... which is why amendment 1 requires opponents to fit the labels:
    y = np.sign(np.random.default_rng(1).normal(size=len(K_q)))
    assert train_mse(K_c, y, 1e-2) > train_mse(K_q, y, 1e-2)


def test_model_complexity_matches_explicit_formula():
    K = _kernel()
    y = np.sign(np.random.default_rng(2).normal(size=len(K)))
    inv = np.linalg.inv(K + 0.01 * np.eye(len(K)))
    assert model_complexity(K, y, 0.01) == pytest.approx(y @ inv @ K @ inv @ y)


def test_holm_adjustment():
    adj = holm(np.array([0.01, 0.04, 0.03, 0.5]))
    assert np.allclose(adj, [0.04, 0.09, 0.09, 0.5])


def _runs(acc):
    idx = pd.MultiIndex.from_product([[0, 1, 2], range(5)], names=["seed", "fold"])
    return pd.DataFrame({"accuracy": acc, "n_train": 80, "n_test": 20}, index=idx)


def test_corrected_test_is_wider_than_naive_paired_t():
    rng = np.random.default_rng(3)
    b = rng.uniform(0.8, 0.9, 15)
    a = b + rng.normal(0.02, 0.02, 15)
    res = corrected_test(_runs(a), _runs(b))
    d = a - b
    naive_half = 2.145 * d.std(ddof=1) / np.sqrt(15)
    assert res["ci_high"] - res["mean_diff"] > naive_half
    assert res["wins_a"] + res["ties"] + res["wins_b"] == 15


def test_corrected_test_rejects_unpaired_runs():
    a = _runs(np.full(15, 0.9))
    with pytest.raises(ValueError):
        corrected_test(a, a.iloc[:10])
