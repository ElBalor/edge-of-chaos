#!/usr/bin/env python3
"""Backprop-free Complex Decision Tree readout on top of CP^28 observables.

The tree never receives a gradient. Each split is chosen by pure MSE (gain)
reduction over candidate thresholds, and each leaf gets a closed-form
shrinkage-regularized residual mean:

    leaf = sum(r_leaf) / (N_leaf + lam)

Features: the 841 gauge-invariant CP^28 observables per tap/block
(29 populations + 406 Re + 406 Im coherence terms), optionally augmented
with the 406 wrapped coherence phases atan2(Im, Re) per tap/block. A split on
a phase column is a genuinely complex-geometry split (periodic angle), while
a split on a raw column is an axis-aligned split on pops/Re/Im.

Boosting: M shallow trees (depth <= 4). Each tree fits the current residual
of the closed-form baseline (mean or an external ridge prediction), with
subsampling of eras and features per tree, and a random feature subset per
node. Predictions are additive with shrinkage eta:

    y_hat^(m)(x) = y_hat^(m-1)(x) + eta * T_m(x)

Guardrails: depth <= 4, eta in [0.01, 0.2], closed-form leaves only
(no backprop, no XGBoost).
"""

from __future__ import annotations

import math
import numpy as np

N_OBS = 841          # 29 populations + 406 Re + 406 Im per tap/block
N_POPS = 29
N_PAIRS = 406        # 29 * 28 / 2


def complex_phase_features(R: np.ndarray):
    """Wrapped coherence phases atan2(Im, Re) from CP^28 observables.

    R shape: (n, k * 841). Each 841 block is
    [29 populations | 406 Re(psi_j psi_k*) | 406 Im(psi_j psi_k*)].
    Returns (phases (n, k * 406) float32, 0) if the width is not a multiple
    of 841.
    """
    R = np.asarray(R, dtype=np.float32)
    if R.ndim != 2 or R.shape[1] == 0 or R.shape[1] % N_OBS != 0:
        return None, 0
    n = R.shape[0]
    b = R.reshape(n, -1, N_OBS)
    re = b[:, :, N_POPS:N_POPS + N_PAIRS]
    im = b[:, :, N_POPS + N_PAIRS:N_OBS]
    ph = np.arctan2(im, re).reshape(n, -1)
    return ph, int(ph.shape[1])


def _leaf_value(r: np.ndarray, lam: float) -> float:
    n = r.size
    if n == 0:
        return 0.0
    return float(r.sum() / (n + lam))


def _best_split(X: np.ndarray, r: np.ndarray, rows: np.ndarray,
                cand_features: np.ndarray, min_child: int, n_cuts: int = 7):
    """Exact gain search over n_cuts quantile thresholds per candidate feature.

    For a candidate feature, sort its values on the node rows and evaluate
    cuts at quantile positions. Gain = sum(L)^2/|L| + sum(R)^2/|R|, which is
    the MSE reduction up to a node constant. Tied boundary values are marked
    invalid so the threshold always separates the two sides cleanly.
    """
    n = rows.size
    if n < 2 * min_child:
        return None
    feats = X[np.ix_(rows, cand_features)]          # (n, C), copy
    order = np.argsort(feats, axis=0, kind="stable")
    Fs = np.take_along_axis(feats, order, axis=0)
    rs = r[rows][order]                              # (n, C)
    cs = np.cumsum(rs, axis=0)
    total = float(r[rows].sum())

    cuts = sorted({int(round(q * n)) for q in np.linspace(0.1, 0.9, n_cuts)})
    cuts = [k for k in cuts if min_child <= k <= n - min_child]
    if not cuts:
        return None

    best_gain = -np.inf
    best_j = -1
    best_thr = 0.0
    for k in cuts:
        nL, nR = k, n - k
        sumL = cs[k - 1]
        sumR = total - sumL
        gain = (sumL * sumL) / nL + (sumR * sumR) / nR
        valid = Fs[k - 1] < Fs[k]
        gain = np.where(valid, gain, -np.inf)
        j = int(np.argmax(gain))
        if gain[j] > best_gain:
            best_gain = float(gain[j])
            best_j = j
            best_thr = 0.5 * float(Fs[k - 1, j] + Fs[k, j])

    if best_j < 0 or not np.isfinite(best_gain):
        return None
    f = int(cand_features[best_j])
    mask = X[rows, f] <= best_thr
    if int(mask.sum()) < min_child or int((~mask).sum()) < min_child:
        return None
    return f, best_thr, best_gain, mask


def _grow_tree(X: np.ndarray, r: np.ndarray, rows: np.ndarray,
               depth: int, max_depth: int, tree_features: np.ndarray,
               max_features_per_node: int, min_child: int, lam: float,
               n_cuts: int, rng: np.random.Generator,
               stats: dict, obs_cols: int):
    n = rows.size
    if depth >= max_depth or n < 2 * min_child:
        stats["leaves"] += 1
        return ("leaf", _leaf_value(r[rows], lam))

    n_cand = min(max_features_per_node, tree_features.size)
    cand = rng.choice(tree_features, size=n_cand, replace=False)
    best = _best_split(X, r, rows, cand, min_child, n_cuts=n_cuts)
    if best is None:
        stats["leaves"] += 1
        return ("leaf", _leaf_value(r[rows], lam))

    f, thr, gain, mask = best
    left = _grow_tree(X, r, rows[mask], depth + 1, max_depth, tree_features,
                      max_features_per_node, min_child, lam, n_cuts, rng,
                      stats, obs_cols)
    right = _grow_tree(X, r, rows[~mask], depth + 1, max_depth, tree_features,
                       max_features_per_node, min_child, lam, n_cuts, rng,
                       stats, obs_cols)
    stats["splits"] += 1
    if f < obs_cols:
        stats["obs_splits"] += 1
    else:
        stats["phase_splits"] += 1
    return ("split", f, thr, left, right)


def _predict_tree(tree, X: np.ndarray) -> np.ndarray:
    n = X.shape[0]
    out = np.empty(n, dtype=np.float64)
    stack = [(tree, np.arange(n))]
    while stack:
        node, rows = stack.pop()
        if rows.size == 0:
            continue
        if node[0] == "leaf":
            out[rows] = node[1]
        else:
            _, f, thr, left, right = node
            mask = X[rows, f] <= thr
            stack.append((left, rows[mask]))
            stack.append((right, rows[~mask]))
    return out


def fit_complex_tree_boost(
    R_ro: np.ndarray, y_ro: np.ndarray, R_te: np.ndarray,
    era_ro: np.ndarray | None = None,
    *,
    projection: bool = False,
    max_depth: int = 3,
    n_trees: int = 25,
    eta: float = 0.05,
    subsample_era: float = 0.8,
    subsample_features: float = 0.5,
    max_features_per_node: int = 256,
    min_child_samples: int = 10,
    lam: float = 20.0,
    n_cuts: int = 7,
    use_phase_features: bool = False,
    init_train: np.ndarray | None = None,
    init_test: np.ndarray | None = None,
    rng_seed: int = 0,
    return_info: bool = False,
):
    """Fit a boosted complex decision tree readout on CP^28 features.

    R_ro, R_te : feature matrices built with the same projection setting.
    y_ro       : readout targets (finite, same order as R_ro).
    era_ro     : era label per readout row; used for per-tree era subsampling.
    init_train/init_test : optional closed-form baseline (e.g. dampened ridge).
                 If None, the baseline is the readout target mean.
    """
    assert 1 <= max_depth <= 4, "complex-tree: max_depth must be 1..4"
    assert 0.01 <= eta <= 0.2, "complex-tree: eta must be in [0.01, 0.2]"
    assert 0 < subsample_era <= 1, "complex-tree: subsample_era out of range"
    assert 0 < subsample_features <= 1, "complex-tree: subsample_features out of range"
    assert max_features_per_node >= 1
    assert min_child_samples >= 1
    assert lam >= 0
    assert n_trees >= 1

    R_ro = np.asarray(R_ro, dtype=np.float32)
    R_te = np.asarray(R_te, dtype=np.float32)
    y_ro = np.asarray(y_ro, dtype=np.float64)
    n_ro, obs_cols = R_ro.shape
    n_te = R_te.shape[0]
    assert R_te.shape[1] == obs_cols, "R_ro and R_te must have the same width"
    assert y_ro.shape == (n_ro,), "y_ro length mismatch"
    assert np.all(np.isfinite(y_ro)), "y_ro has non-finite values"

    # ---- feature view: CP^28 observables + optional wrapped coherence phases
    n_phase = 0
    if use_phase_features:
        ph_ro, n_phase = complex_phase_features(R_ro)
        ph_te, _ = complex_phase_features(R_te)
        if n_phase > 0:
            X_ro = np.concatenate([R_ro, ph_ro], axis=1)
            X_te = np.concatenate([R_te, ph_te], axis=1)
        else:
            X_ro, X_te = R_ro, R_te
    else:
        X_ro, X_te = R_ro, R_te
    total_features = X_ro.shape[1]

    # ---- eras for subsampling
    if era_ro is None:
        era_ro = np.zeros(n_ro, dtype=np.int64)
    else:
        era_ro = np.asarray(era_ro)
    uniq_eras = np.unique(era_ro)

    # ---- closed-form baseline predictions
    if init_train is None:
        y_bar = float(y_ro.mean())
        base_train = np.full(n_ro, y_bar, dtype=np.float64)
    else:
        base_train = np.asarray(init_train, dtype=np.float64).copy()
    if init_test is None:
        base_test = np.full(n_te, float(y_ro.mean()), dtype=np.float64)
    else:
        base_test = np.asarray(init_test, dtype=np.float64).copy()

    train_pred = base_train.copy()
    test_pred = base_test.copy()
    rng = np.random.default_rng(rng_seed)
    tree_infos = []
    mse_before = float(np.mean((y_ro - train_pred) ** 2))

    for m in range(n_trees):
        # ---- era subsample for this tree
        if uniq_eras.size > 1:
            n_es = max(1, int(math.ceil(uniq_eras.size * subsample_era)))
            chosen_eras = rng.choice(uniq_eras, size=n_es, replace=False)
            tree_rows = np.flatnonzero(np.isin(era_ro, chosen_eras))
        else:
            tree_rows = np.arange(n_ro)
        if tree_rows.size < min_child_samples:
            tree_rows = np.arange(n_ro)

        # ---- feature subsample for this tree
        n_fs = max(1, int(math.ceil(total_features * subsample_features)))
        tree_features = rng.choice(total_features, size=n_fs, replace=False)

        residual = y_ro - train_pred
        stats = {"leaves": 0, "splits": 0, "obs_splits": 0, "phase_splits": 0}
        tree = _grow_tree(X_ro, residual, tree_rows, 0, max_depth,
                          tree_features, max_features_per_node,
                          min_child_samples, lam, n_cuts, rng, stats, obs_cols)

        t_tr = _predict_tree(tree, X_ro)
        t_te = _predict_tree(tree, X_te)
        train_pred = train_pred + eta * t_tr
        test_pred = test_pred + eta * t_te

        tree_infos.append({
            "tree_idx": m,
            "leaves": int(stats["leaves"]),
            "splits": int(stats["splits"]),
            "obs_splits": int(stats["obs_splits"]),
            "phase_splits": int(stats["phase_splits"]),
            "rows_used": int(tree_rows.size),
        })

    train_pred = np.clip(train_pred, -10.0, 10.0)
    test_pred = np.clip(test_pred, -10.0, 10.0)
    if return_info:
        info = {
            "n_trees": n_trees,
            "eta": eta,
            "max_depth": max_depth,
            "lam": lam,
            "min_child_samples": min_child_samples,
            "max_features_per_node": max_features_per_node,
            "subsample_era": subsample_era,
            "subsample_features": subsample_features,
            "projection": projection,
            "n_features_obs": int(obs_cols),
            "n_features_phase": int(n_phase),
            "n_features_total": int(total_features),
            "mse_before": mse_before,
            "mse_after": float(np.mean((y_ro - train_pred) ** 2)),
            "trees": tree_infos,
        }
        return test_pred, info
    return test_pred


def run_complex_tree_projection_off(R_ro, y_ro, R_te, **kwargs):
    """Convenience wrapper: projection OFF features + complex tree boosting."""
    kwargs.setdefault("max_depth", 3)
    kwargs.pop("projection", None)
    return fit_complex_tree_boost(R_ro, y_ro, R_te, projection=False, **kwargs)


def run_complex_tree_projection_on(R_ro, y_ro, R_te, **kwargs):
    """Convenience wrapper: projection ON features + complex tree boosting."""
    kwargs.setdefault("max_depth", 3)
    kwargs.pop("projection", None)
    return fit_complex_tree_boost(R_ro, y_ro, R_te, projection=True, **kwargs)
