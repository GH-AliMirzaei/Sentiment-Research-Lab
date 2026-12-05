"""Offline tests of P13 core mechanics, no dataset downloads."""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from paperlab.p13_bopso import (
    OBJECTIVES, _fitness, bopso_select,
    boolean_add, boolean_subtract, boolean_xor, filter_scores,
)


def simple_data():
    # X=3 terms; term 0 predicts positive, term 1 negative, term 2 noisy.
    X = sparse.csr_matrix([
        [1, 0, 1], [1, 0, 0], [1, 0, 1],
        [0, 1, 0], [0, 1, 1], [0, 1, 0],
    ], dtype=float)
    y = np.array([1, 1, 1, 0, 0, 0])
    return X, y


def test_boolean_add_is_or():
    assert boolean_add(np.array([1, 0, 0]), np.array([0, 1, 0])).astype(int).tolist() == [1, 1, 0]


def test_boolean_subtract_is_and_not():
    assert boolean_subtract(np.array([1, 0, 1]), np.array([0, 1, 1])).astype(int).tolist() == [1, 0, 0]


def test_boolean_xor_is_exclusive_or():
    assert boolean_xor(np.array([1, 0, 1]), np.array([1, 1, 0])).astype(int).tolist() == [0, 1, 1]


@pytest.mark.parametrize("method", OBJECTIVES)
def test_feature_score_finite_nonnegative(method):
    X, y = simple_data()
    s = filter_scores(X, y, method)
    assert s.shape == (3,)
    assert np.all(np.isfinite(s)) and np.all(s >= 0)


def test_strong_term_information_gain():
    X, y = simple_data()
    s = filter_scores(X, y, "information_gain")
    assert s[0] > s[2]


def test_score_constant_column_stable():
    X, y = simple_data()
    arr = X.toarray()
    arr[:, 2] = 1
    assert filter_scores(sparse.csr_matrix(arr), y, "symmetrical_uncertainty")[2] == pytest.approx(0.)


def test_disallow_negative_tfidf():
    X, y = simple_data()
    X = X.copy()
    X[0, 0] = -1
    with pytest.raises(ValueError):
        filter_scores(X, y, "chi2")


def test_disallow_one_class():
    X, y = simple_data()
    with pytest.raises(ValueError):
        filter_scores(X, np.zeros_like(y), "chi2")


def test_correl_requires_binary():
    X, y = simple_data()
    with pytest.raises(ValueError):
        filter_scores(X, np.arange(6), "correlation")


def test_unknown_objective():
    X, y = simple_data()
    with pytest.raises(ValueError):
        filter_scores(X, y, "unknown")


def test_fitness_rejects_empty():
    v = _fitness(np.array([[0, 0, 0], [1, 0, 0]]), np.array([1., 2., 3.]), alpha=.85)
    assert np.isinf(v[0]) and np.isfinite(v[1])


def test_bopso_deterministic():
    s = np.array([1., .8, .2, .1, .04])
    a = bopso_select(s, swarm_size=8, iterations=10, seed=42)
    b = bopso_select(s, swarm_size=8, iterations=10, seed=42)
    assert np.array_equal(a.mask, b.mask)
    assert a.history == b.history


def test_bopso_both_updates_valid():
    for mode in ("paper_or", "reversible_xor"):
        v = bopso_select(np.arange(1, 11), swarm_size=6, iterations=5, update=mode)
        assert v.mask.dtype == bool
        assert v.feature_count >= 1
        assert len(v.history) == 6


def test_global_best_nonincreasing():
    out = bopso_select(np.arange(1, 11), iterations=15)
    assert all(after <= before + 1e-12 for before, after in zip(out.history, out.history[1:]))


def test_invalid_bopso_settings():
    with pytest.raises(ValueError):
        bopso_select([1, 2, 3], swarm_size=1)
    with pytest.raises(ValueError):
        bopso_select([1, 2, 3], update="sigmoid")
    with pytest.raises(ValueError):
        bopso_select([1, 2, 3], alpha=1.)


def test_bopso_selected_nonzero_on_zero_scores():
    out = bopso_select([0., 0., 0., 0.], swarm_size=5, iterations=5)
    assert out.feature_count > 0
