"""
Additive decomposition of inequality via generalized entropy (GE) indices.

Standalone module (only depends on NumPy). Implements the individual/group
unfairness decomposition of

    Speicher, T., Heidari, H., Grgic-Hlaca, N., Gummadi, K. P., Singla, A.,
    Weller, A., & Zafar, M. B. (2018). "A Unified Approach to Quantifying
    Algorithmic Unfairness: Measuring Individual & Group Unfairness via
    Inequality Indices". KDD 2018.

with the limiting cases alpha = 0 and alpha = 1 taken from

    Shorrocks, A. F. (1980). "The Class of Additively Decomposable Inequality
    Measures". Econometrica 48(3), 613-625.

Notation
--------
x      : non-negative vector of individual "benefits" / losses (n entries).
         What x means is up to the caller, e.g. |y_true - y_pred|,
         1 - correct, or Speicher's benefit b_i = y_pred_i - y_true_i + 1.
mu     : mean of x.
g      : one group label per individual; for group g, x_g is the sub-vector,
         n_g its size and mu_g its mean.

Generalized entropy index (Speicher et al., Eq. 3 / Shorrocks 1980):

    alpha not in {0, 1}:  F(x) = 1/(n a (a-1)) * sum_i [ (x_i/mu)^a - 1 ]
    alpha = 1 (Theil T):  F(x) = 1/n * sum_i (x_i/mu) ln(x_i/mu)
    alpha = 0 (MLD):      F(x) = -1/n * sum_i ln(x_i/mu)
    alpha = 2:            F(x) = var(x) / (2 mu^2)   (half squared CV)

Additive decomposition (Speicher et al., Sec. 2.3, Eq. 5):

    F(x) = Delta_w(x) + Delta_b(x)
    Delta_w(x) = sum_g (n_g/n) (mu_g/mu)^a F(x_g)
    Delta_b(x) = F(x_bar),  x_bar_i = mu_{g_i}

For alpha = 2 the within-group weight is (n_g mu_g^2) / (n mu^2).

All functions accept optional sample weights w (e.g. from reweighing). With
weights, n is replaced by ||w||_1, n_g by the group weight mass, and means are
weighted means; the decomposition remains exact.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

__all__ = [
    "generalized_entropy_index",
    "within_group_inequality",
    "between_group_inequality",
    "decompose_inequality",
]


# ---------------------------------------------------------------------------
# Input handling
# ---------------------------------------------------------------------------

def _prepare(x, weights=None, groups=None):
    """Validate inputs and return float arrays (x, w[, groups])."""
    x = np.asarray(x, dtype=float).ravel()
    if x.size == 0:
        raise ValueError("x must be non-empty.")
    if not np.all(np.isfinite(x)):
        raise ValueError("x must contain only finite values.")
    if np.any(x < 0):
        raise ValueError("Generalized entropy indices require x >= 0.")

    if weights is None:
        w = np.ones_like(x)
    else:
        w = np.asarray(weights, dtype=float).ravel()
        if w.shape != x.shape:
            raise ValueError("weights must have the same length as x.")
        if not np.all(np.isfinite(w)) or np.any(w < 0):
            raise ValueError("weights must be finite and non-negative.")
        if w.sum() <= 0:
            raise ValueError("weights must have positive sum.")

    if groups is None:
        return x, w
    groups = np.asarray(groups).ravel()
    if groups.shape != x.shape:
        raise ValueError("groups must have the same length as x.")
    return x, w, groups


def _ge(x: np.ndarray, w: np.ndarray, alpha: float) -> float:
    """Weighted GE index on already-validated arrays.

    F(x, w) = 1/(a (a-1)) * sum_i (w_i/||w||_1) [ (x_i/mu)^a - 1 ],
    mu = sum_i w_i x_i / ||w||_1, with the alpha = 0, 1 limits.
    """
    p = w / w.sum()
    mu = float(np.dot(p, x))
    if mu == 0.0:
        # Everybody has x = 0: perfect equality by convention.
        return 0.0
    r = x / mu

    if alpha == 1:
        # Theil index; 0 * ln(0) := 0.
        with np.errstate(divide="ignore", invalid="ignore"):
            terms = np.where(r > 0, r * np.log(r), 0.0)
        return float(np.dot(p, terms))

    if alpha == 0:
        # Mean log deviation; undefined if some (positively weighted) x_i = 0.
        if np.any((x == 0) & (p > 0)):
            raise ValueError("alpha=0 requires strictly positive x.")
        mask = p > 0
        return float(-np.dot(p[mask], np.log(r[mask])))

    if alpha < 0 and np.any((x == 0) & (p > 0)):
        raise ValueError("alpha<0 requires strictly positive x.")
    mask = p > 0
    return float(np.dot(p[mask], r[mask] ** alpha - 1.0) / (alpha * (alpha - 1.0)))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generalized_entropy_index(
    x: np.ndarray,
    alpha: float = 2.0,
    weights: Optional[np.ndarray] = None,
) -> float:
    """Generalized entropy index F(x) -- total inequality of x.

    Speicher et al. (2018), Eq. (3):

        F(x) = 1/(n a (a-1)) * sum_i [ (x_i/mu)^a - 1 ]      (a not in {0,1})

    Limits (Shorrocks 1980): a=1 -> Theil index (1/n) sum (x_i/mu) ln(x_i/mu);
    a=0 -> mean log deviation -(1/n) sum ln(x_i/mu). For a=2 this equals
    var(x) / (2 mu^2) (population variance).

    Weighted version (``weights`` given):

        F(x, w) = 1/(a (a-1)) * sum_i (w_i/||w||_1) [ (x_i/mu_w)^a - 1 ]

    Parameters
    ----------
    x : array-like, shape (n,)
        Non-negative individual benefits/losses.
    alpha : float, default 2.0
        Inequality-aversion parameter. alpha <= 0 requires x > 0.
    weights : array-like, shape (n,), optional
        Non-negative sample weights.

    Returns
    -------
    float
        F(x) >= 0; 0 iff all x_i are equal (0 if all x_i = 0).
    """
    x, w = _prepare(x, weights)
    return _ge(x, w, float(alpha))


def within_group_inequality(
    x: np.ndarray,
    groups: np.ndarray,
    alpha: float = 2.0,
    weights: Optional[np.ndarray] = None,
) -> float:
    """Within-group component Delta_w(x).

    Speicher et al. (2018), Eq. (5):

        Delta_w(x) = sum_g (n_g/n) (mu_g/mu)^a F(x_g)

    For a=2 the weight is (mu_g^2 n_g) / (mu^2 n). For a=0 it is n_g/n and
    for a=1 it is (n_g/n)(mu_g/mu). With sample weights, n_g/n is replaced
    by the group's share of the total weight and means are weighted.

    Parameters
    ----------
    x : array-like, shape (n,)
        Non-negative individual benefits/losses.
    groups : array-like, shape (n,)
        Group label of each individual (any hashable dtype).
    alpha : float, default 2.0
    weights : array-like, shape (n,), optional

    Returns
    -------
    float
    """
    x, w, groups = _prepare(x, weights, groups)
    return _within(x, w, groups, float(alpha))


def _within(x, w, groups, alpha):
    W = w.sum()
    mu = float(np.dot(w, x) / W)
    if mu == 0.0:
        return 0.0
    total = 0.0
    for g in np.unique(groups):
        m = groups == g
        W_g = w[m].sum()
        if W_g == 0:
            continue
        # Raises for alpha <= 0 with zeros; returns 0 for an all-zero group.
        f_g = _ge(x[m], w[m], alpha)
        if f_g == 0.0:
            continue
        mu_g = float(np.dot(w[m], x[m]) / W_g)
        total += (W_g / W) * (mu_g / mu) ** alpha * f_g
    return float(total)


def between_group_inequality(
    x: np.ndarray,
    groups: np.ndarray,
    alpha: float = 2.0,
    weights: Optional[np.ndarray] = None,
) -> float:
    """Between-group component Delta_b(x).

    Speicher et al. (2018), Eq. (5):

        Delta_b(x) = F(x_bar),   x_bar_i = mu_{g_i}

    i.e. the GE index of the vector in which every individual's value is
    replaced by the mean of their group (same as AIF360's
    ``between_group_generalized_entropy_index``).

    Parameters
    ----------
    x : array-like, shape (n,)
    groups : array-like, shape (n,)
    alpha : float, default 2.0
    weights : array-like, shape (n,), optional

    Returns
    -------
    float
    """
    x, w, groups = _prepare(x, weights, groups)
    return _between(x, w, groups, float(alpha))


def _group_mean_vector(x, w, groups):
    x_bar = np.empty_like(x)
    for g in np.unique(groups):
        m = groups == g
        W_g = w[m].sum()
        x_bar[m] = np.dot(w[m], x[m]) / W_g if W_g > 0 else 0.0
    return x_bar


def _between(x, w, groups, alpha):
    return _ge(_group_mean_vector(x, w, groups), w, alpha)


def decompose_inequality(
    x: np.ndarray,
    groups: np.ndarray,
    alpha: float = 2.0,
    weights: Optional[np.ndarray] = None,
) -> dict:
    """Full additive decomposition F(x) = Delta_w(x) + Delta_b(x).

    Speicher et al. (2018), Sec. 2.3: GE indices are additively decomposable
    (Shorrocks 1980), so total inequality splits exactly into a within-group
    term (individual unfairness inside each sensitive group) and a
    between-group term (group unfairness).

    Parameters
    ----------
    x : array-like, shape (n,)
        Non-negative individual benefits/losses.
    groups : array-like, shape (n,)
        Group label of each individual.
    alpha : float, default 2.0
    weights : array-like, shape (n,), optional

    Returns
    -------
    dict
        {"total": F(x), "within": Delta_w, "between": Delta_b,
         "check": Delta_w + Delta_b}. ``check`` should equal ``total`` up to
        floating-point error.
    """
    x, w, groups = _prepare(x, weights, groups)
    alpha = float(alpha)
    total = _ge(x, w, alpha)
    within = _within(x, w, groups, alpha)
    between = _between(x, w, groups, alpha)
    return {
        "total": total,
        "within": within,
        "between": between,
        "check": within + between,
    }
