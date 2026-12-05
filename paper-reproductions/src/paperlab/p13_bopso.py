"""P13 research reimplementation, NOT the authors' released code.

Reference: Sharma et al., Scientific Reports 15, 38923 (2025).
DOI: 10.1038/s41598-025-22894-3

Real-valued inertia/c1/c2 -> Boolean conversion is under-specified in the
paper. We use explicitly documented Bernoulli control masks. Equation (9)
uses OR and is therefore monotone; `reversible_xor` is an *extension*,
not the algorithm in the manuscript. No test-set labels enter selection.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy import sparse
from sklearn.feature_selection import chi2

OBJECTIVES = (
    "chi2", "correlation", "gain_ratio", "information_gain",
    "symmetrical_uncertainty",
)


def boolean_add(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.logical_or(a, b)


def boolean_subtract(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.logical_and(a, np.logical_not(b))


def boolean_xor(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.logical_xor(a, b)


def _entropy_prob(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return -np.sum(np.where(p > 0, p * np.log2(np.clip(p, 1e-15, None)), 0.), axis=-1)


def filter_scores(X: sparse.spmatrix, y: np.ndarray, method: str) -> np.ndarray:
    """Fit-only unsupervised-per-feature scores using training split.

    Information measures discretize TF-IDF to term presence/absence (documented
    deviation from WEKA's potential discrete numeric binning). The correlation
    metric is point-biserial absolute correlation for binary labels.
    """
    if method not in OBJECTIVES:
        raise ValueError(f"Unknown objective: {method}")
    X = sparse.csr_matrix(X)
    y = np.asarray(y)
    if X.shape[0] != len(y):
        raise ValueError("X/y length mismatch")
    if np.any(X.data < 0):
        raise ValueError("Expected nonnegative TF-IDF features")
    classes, yi = np.unique(y, return_inverse=True)
    if len(classes) < 2:
        raise ValueError("At least two classes needed")
    if method == "chi2":
        result = chi2(X, yi)[0]
        return np.nan_to_num(result, nan=0., posinf=0., neginf=0.)
    n, d = X.shape
    B = X.copy()
    B.data = np.ones_like(B.data)
    B.eliminate_zeros()
    present = np.asarray(B.sum(axis=0)).ravel().astype(float)
    class_totals = np.bincount(yi).astype(float)
    n_classes = len(classes)
    positives = np.vstack([
        np.asarray(B[yi == c].sum(axis=0)).ravel() for c in range(n_classes)
    ]).T.astype(float)
    if method == "correlation":
        if n_classes != 2:
            raise ValueError("Correlation objective requires binary labels")
        p_x = present / n
        p_y = class_totals[1] / n
        cov = positives[:, 1] / n - p_x * p_y
        denom = np.sqrt(np.maximum(p_x * (1. - p_x) * p_y * (1. - p_y), 0.))
        return np.divide(np.abs(cov), denom, out=np.zeros(d), where=denom > 0)
    absent = class_totals.reshape(1, -1) - positives
    joint = np.stack([positives, absent], axis=1) / n  # d x 2 x k
    px = joint.sum(axis=2)  # d x 2
    py = class_totals / n
    denom = px[:, :, None] * py[None, None, :]
    ratio = np.divide(joint, denom, out=np.ones_like(joint), where=denom > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mi = np.sum(np.where(joint > 0, joint * np.log2(np.maximum(ratio, 1e-15)), 0), axis=(1, 2))
    mi = np.maximum(mi, 0)
    if method == "information_gain":
        return mi
    hx = _entropy_prob(px)
    if method == "gain_ratio":
        return np.divide(mi, hx, out=np.zeros(d), where=hx > 1e-12)
    hy = _entropy_prob(py)
    return np.divide(2 * mi, hx + hy, out=np.zeros(d), where=hx + hy > 1e-12)


@dataclass
class SwarmResult:
    mask: np.ndarray
    fitness: float
    history: list[float]
    feature_count: int


def _fitness(masks: np.ndarray, scores: np.ndarray, alpha: float) -> np.ndarray:
    masks = np.asarray(masks, dtype=bool)
    if masks.ndim == 1:
        masks = masks[None, :]
    scores = np.maximum(np.nan_to_num(scores, nan=0., posinf=0., neginf=0.), 0.)
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    total = float(scores.sum())
    if total <= 0:
        # No discriminative signal; minimize size while requiring >=1 feature.
        term = np.ones(masks.shape[0], dtype=float)
    else:
        term = 1. - masks.astype(float).dot(scores) / total
    size = masks.mean(axis=1)
    cost = alpha * term + (1. - alpha) * size
    cost[~masks.any(axis=1)] = float('inf')
    return cost


def bopso_select(scores: np.ndarray, swarm_size: int = 30, iterations: int = 100,
                 w: float = 0.729, c1: float = 1.494, c2: float = 1.494,
                 seed: int = 42, alpha: float = 0.85,
                 update: str = "paper_or") -> SwarmResult:
    """Boolean PSO, Eq 8/9 interpreted with Bernoulli conversion.

    The paper does not define conversion of real-valued control coefficients to
    Boolean masks. Here P(gate=1)=clip(coefficient * U(0,1),0,1). The XOR in Eq
    8 is literal XOR; binary adder is OR, binary subtractor is AND-NOT.
    'paper_or' matches the irreversible OR position update of Eq 9.
    'reversible_xor' replaces the position OR with XOR for an ablation only.
    """
    scores = np.asarray(scores, dtype=float).ravel()
    if scores.size < 2 or not np.all(np.isfinite(scores)):
        raise ValueError("scores must have at least two finite entries")
    if swarm_size < 2 or iterations < 1:
        raise ValueError("swarm_size>=2 and iterations>=1 required")
    if update not in ("paper_or", "reversible_xor"):
        raise ValueError("Unknown update")
    rng = np.random.default_rng(seed)
    n, d = swarm_size, len(scores)
    x = rng.random((n, d)) < 0.5
    velocity = rng.random((n, d)) < 0.5
    personal = x.copy()
    personal_cost = _fitness(x, scores, alpha)
    best_i = int(np.argmin(personal_cost))
    best = personal[best_i].copy()
    best_cost = float(personal_cost[best_i])
    history = [best_cost]

    def coefficient_mask(coefficient: float) -> np.ndarray:
        probabilities = np.clip(coefficient * rng.random((n, d)), 0., 1.)
        return rng.random((n, d)) < probabilities

    for _ in range(iterations):
        w_bits = coefficient_mask(w)
        r1_bits = coefficient_mask(c1)
        r2_bits = coefficient_mask(c2)
        personal_delta = boolean_subtract(personal, x)
        global_delta = boolean_subtract(best[None, :], x)
        velocity = boolean_add(
            boolean_xor(w_bits, velocity),
            boolean_add(boolean_xor(r1_bits, personal_delta),
                        boolean_xor(r2_bits, global_delta)),
        )
        if update == "paper_or":
            x = boolean_add(x, velocity)
        else:
            x = boolean_xor(x, velocity)
        costs = _fitness(x, scores, alpha)
        improved = costs < personal_cost
        personal[improved] = x[improved]
        personal_cost[improved] = costs[improved]
        best_i = int(np.argmin(personal_cost))
        if personal_cost[best_i] < best_cost:
            best_cost = float(personal_cost[best_i])
            best = personal[best_i].copy()
        history.append(best_cost)
    return SwarmResult(mask=best, fitness=best_cost, history=history,
                       feature_count=int(best.sum()))
