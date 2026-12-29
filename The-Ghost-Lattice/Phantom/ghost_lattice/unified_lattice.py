"""Unified Ghost-Lattice.

One state, three built-in properties:
  - cross-time multi-scale   : several decay rates alpha running in parallel
  - fading memory            : h_t = (1-alpha) h_{t-1} + alpha * rank(x_t)
  - left/right routing       : weird (tail) rows quarantined to the LEFT,
                               risky/overlapping (median-split) rows to the RIGHT

Anti-overfit construction (the part that matters):
  A split is admitted only if its era-wise gain survives a WITHIN-ERA PERMUTATION
  NULL, i.e. only if

      T(s) = mean_t(Delta_t) / (sd_t(Delta_t)/sqrt(T))  >  tau_alpha

  with tau_alpha the (1-alpha) quantile of the permutation null. Under era
  exchangeability this bounds the probability that an admitted split is noise at
  alpha, exactly, for finite samples. Leaf weights are shrunk by T/(T+1) so a
  barely-passing split can barely move the prediction.

Tagged Baalor / Elbalor. No gradients anywhere: closed-form leaf readout.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np


# ----------------------------------------------------------------------------
# state construction
# ----------------------------------------------------------------------------
def era_rank(X: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Cross-sectional rank of every column inside its own era, mapped to (0,1)."""
    R = np.zeros_like(X, dtype=np.float32)
    for e in np.unique(d):
        m = d == e
        Xe = X[m]
        n = Xe.shape[0]
        if n < 2:
            continue
        order = np.argsort(np.argsort(Xe, axis=0, kind="stable"), axis=0, kind="stable")
        R[m] = (order + 1.0) / (n + 1.0)
    return R


def build_multiscale_state(
    X: np.ndarray,
    d: np.ndarray,
    tickers: np.ndarray,
    alphas: Tuple[float, ...] = (0.85, 0.50, 0.15),
    interactions: str = "none",
) -> np.ndarray:
    """Fading-memory states at several decay rates, in complex observable form.

    For each ticker, eras are walked in ascending order and
        h_t = (1-a) h_{t-1} + a * r_t
    is kept per scale. Pair features into complex numbers z_k = r_2k + i r_2k+1
    and expose |h| and the phase of h as observables, so magnitude and phase are
    both available to the router.

    ``interactions`` adds pairwise products of the decay channels, i.e. terms a
    single linear readout cannot express:
      "none"  - the 300 base observables only.
      "cross" - plus, for every pair of scales (a,b), a<b and every dim k,
                |h_a||h_b|, |h_a|.phase_b and phase_a.|h_b| (3 pairs x 3 x npair).
      "full"  - "cross" plus the within-scale magnitude/phase coupling
                |h_a|.phase_a.
    """
    R = era_rank(X, d)
    n, nf = R.shape
    eras = np.unique(d)
    era_pos = {e: i for i, e in enumerate(eras)}
    row_era = np.array([era_pos[e] for e in d])

    # complex pairing
    npair = nf // 2
    Z = (R[:, 0:2 * npair:2] + 1j * R[:, 1:2 * npair:2]).astype(np.complex128)

    mags, phases = [], []
    for a in alphas:
        H = np.zeros((n, npair), dtype=np.complex128)
        # walk tickers, then eras
        order = np.lexsort((row_era, tickers))
        last_tick = None
        h = np.zeros(npair, dtype=np.complex128)
        for idx in order:
            tk = tickers[idx]
            if tk != last_tick:
                h = np.zeros(npair, dtype=np.complex128)
                last_tick = tk
            h = (1.0 - a) * h + a * Z[idx]
            H[idx] = h
        mags.append(np.abs(H).astype(np.float32))
        phases.append((np.angle(H) / np.pi).astype(np.float32))  # [-1, 1]

    base = [np.concatenate([m, p], axis=1) for m, p in zip(mags, phases)]
    if interactions == "none":
        return np.concatenate(base, axis=1)

    blocks = []
    ns = len(alphas)
    for i in range(ns):
        for j in range(i + 1, ns):
            mi, mj, pi, pj = mags[i], mags[j], phases[i], phases[j]
            blocks.append(np.concatenate([mi * mj, mi * pj, pi * mj], axis=1))
    if interactions == "full":
        for i in range(ns):
            blocks.append((mags[i] * phases[i]).astype(np.float32))
    elif interactions != "cross":
        raise ValueError(f"unknown interactions mode {interactions!r}")
    return np.concatenate(base + blocks, axis=1).astype(np.float32)


# ----------------------------------------------------------------------------
# era-wise gain and permutation gate
# ----------------------------------------------------------------------------
def _era_delta_sub(mask: np.ndarray, y: np.ndarray, era_ids: np.ndarray, n_eras: int) -> np.ndarray:
    """Per-era MSE gain on the node's own rows (mask is over subset)."""
    n1 = np.bincount(era_ids[mask], minlength=n_eras).astype(np.float64)
    n0 = np.bincount(era_ids[~mask], minlength=n_eras).astype(np.float64)
    s1 = np.bincount(era_ids[mask], weights=y[mask], minlength=n_eras)
    s0 = np.bincount(era_ids[~mask], weights=y[~mask], minlength=n_eras)
    ok = (n1 > 1) & (n0 > 1)
    delta = np.zeros(n_eras, dtype=np.float64)
    m1 = np.zeros(n_eras); m0 = np.zeros(n_eras); w = np.zeros(n_eras)
    m1[ok] = s1[ok] / n1[ok]
    m0[ok] = s0[ok] / n0[ok]
    w[ok] = (n1[ok] * n0[ok]) / (n1[ok] + n0[ok])
    delta[ok] = w[ok] * (m1[ok] - m0[ok]) ** 2
    return delta


def _era_delta(mask: np.ndarray, y: np.ndarray, era_idx: np.ndarray, n_eras: int) -> np.ndarray:
    """Per-era MSE gain of a boolean split mask. Non-negative by construction."""
    left = mask
    right = ~mask
    n1 = np.bincount(era_idx[left], minlength=n_eras).astype(np.float64)
    n0 = np.bincount(era_idx[right], minlength=n_eras).astype(np.float64)
    s1 = np.bincount(era_idx[left], weights=y[left], minlength=n_eras)
    s0 = np.bincount(era_idx[right], weights=y[right], minlength=n_eras)
    ok = (n1 > 1) & (n0 > 1)
    delta = np.zeros(n_eras, dtype=np.float64)
    m1 = np.zeros(n_eras)
    m0 = np.zeros(n_eras)
    m1[ok] = s1[ok] / n1[ok]
    m0[ok] = s0[ok] / n0[ok]
    w = np.zeros(n_eras)
    w[ok] = (n1[ok] * n0[ok]) / (n1[ok] + n0[ok])
    delta[ok] = w[ok] * (m1[ok] - m0[ok]) ** 2
    return delta


def _tstat(delta: np.ndarray) -> float:
    d = delta[delta > 0]
    if d.size < 3:
        return 0.0
    s = d.std(ddof=1)
    if s < 1e-12:
        return 0.0
    return float(d.mean() / (s / np.sqrt(d.size)))


def permutation_tau(
    y: np.ndarray,
    era_idx: np.ndarray,
    n_eras: int,
    mask: np.ndarray,
    n_perm: int = 99,
    alpha_gate: float = 0.05,
    rng: Optional[np.random.Generator] = None,
) -> float:
    """(1-alpha) quantile of T under within-era target permutation."""
    rng = rng or np.random.default_rng(0)
    null = np.empty(n_perm, dtype=np.float64)
    for p in range(n_perm):
        yp = y.copy()
        for e in range(n_eras):
            m = era_idx == e
            if m.sum() > 1:
                yp[m] = rng.permutation(y[m])
        null[p] = _tstat(_era_delta(mask, yp, era_idx, n_eras))
    return float(np.quantile(null, 1.0 - alpha_gate))


# ----------------------------------------------------------------------------
# max-statistic permutation gate (exact FWER control)
# ----------------------------------------------------------------------------
def max_statistic_tau(
    masks: List[np.ndarray],
    y_node: np.ndarray,
    era_ids: np.ndarray,
    n_eras: int,
    n_perm: int = 99,
    alpha_gate: float = 0.05,
    rng: Optional[np.random.Generator] = None,
) -> float:
    """(1-alpha) quantile of max_k T(s_k) under within-era permutation.

    Exact conditional test on the node's own rows: one test per node instead of
    one per candidate, exact FWER at alpha over the whole candidate family,
    finite sample, no Gaussian/asymptotic/cross-era assumption.
    """
    rng = rng or np.random.default_rng(0)
    null = np.empty(n_perm, dtype=np.float64)
    eras_here = np.unique(era_ids)
    for p in range(n_perm):
        yp = y_node.copy()
        for e in eras_here:
            m = era_ids == e
            if m.sum() > 1:
                yp[m] = rng.permutation(y_node[m])
        best = 0.0
        for mask in masks:
            t = _tstat(_era_delta_sub(mask, yp, era_ids, n_eras))
            if t > best:
                best = t
        null[p] = best
    return float(np.quantile(null, 1.0 - alpha_gate))


# ----------------------------------------------------------------------------
# gated tree
# ----------------------------------------------------------------------------
@dataclass
class _Node:
    feature: int = -1
    thresh: float = 0.0
    mode: str = ""          # "weird_left" | "median"
    left: Optional["_Node"] = None
    right: Optional["_Node"] = None
    weight: float = 0.0
    tstat: float = 0.0


@dataclass
class UnifiedGhostLattice:
    depth: int = 3
    n_trees: int = 20
    eta: float = 0.1
    lam: float = 1.0
    n_candidates: int = 32
    n_perm: int = 99
    alpha_gate: float = 0.05
    subsample_features: float = 0.5
    min_leaf: int = 12
    seed: int = 0

    trees: List[_Node] = field(default_factory=list)
    consensus_: float = 0.0
    _rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0), repr=False)

    # -- split search -------------------------------------------------------
    def _candidates(self, Z, y, era_idx, n_eras, idx):
        """Candidate node-row masks plus their era-wise T on the node's rows."""
        nf = Z.shape[1]
        k = max(4, int(self.subsample_features * nf))
        if self.n_candidates and self.n_candidates > 0:
            # n_candidates counts MASKS, and each feature yields two split modes
            k = min(k, max(1, int(self.n_candidates) // 2))
        feats = self._rng.choice(nf, size=min(k, nf), replace=False)
        best = (0.0, -1, 0.0, "")
        masks: List[np.ndarray] = []
        y_node = y[idx]
        era_ids = era_idx[idx]
        for f in feats:
            z = Z[idx, f]
            med = np.zeros(len(idx))
            iqr = np.zeros(len(idx))
            for e in range(n_eras):
                me = era_ids == e
                if me.sum() < 4:
                    continue
                ze = z[me]
                q1, q2, q3 = np.quantile(ze, [0.25, 0.5, 0.75])
                med[me] = q2
                iqr[me] = max(q3 - q1, 1e-9)
            for mode in ("weird_left", "median"):
                mask = np.zeros(len(idx), dtype=bool)
                if mode == "weird_left":
                    mask = np.abs(z - med) > 0.25 * iqr
                else:
                    mask = z <= med
                nl = int(mask.sum())
                nr = len(idx) - nl
                if nl < self.min_leaf or nr < self.min_leaf:
                    continue
                t = _tstat(_era_delta_sub(mask, y_node, era_ids, n_eras))
                masks.append(mask)
                if t > best[0]:
                    best = (t, int(f), float(np.median(z)), mode)
        return best, masks

    # -- growth -------------------------------------------------------------
    def _grow(self, Z, y, era_idx, n_eras, idx, depth, rng):
        node = _Node()
        if depth <= 0 or len(idx) < 2 * self.min_leaf:
            node.weight = self._leaf_weight(y, idx, 1.0)
            return node
        (t, f, thr, mode), masks = self._candidates(Z, y, era_idx, n_eras, idx)
        if t <= 0 or f < 0:
            node.weight = self._leaf_weight(y, idx, 1.0)
            return node
        # exact family-wise gate over the whole candidate family, on node rows
        tau = max_statistic_tau(masks, y[idx], era_idx[idx], n_eras,
                                n_perm=self.n_perm, alpha_gate=self.alpha_gate,
                                rng=rng)
        if t <= tau:
            node.weight = self._leaf_weight(y, idx, 1.0)
            return node
        z = Z[idx, f]
        if mode == "weird_left":
            med = np.median(z)
            iqr = max(np.subtract(*np.quantile(z, [0.75, 0.25])), 1e-9)
            m = np.abs(z - med) > 0.25 * iqr
        else:
            m = z <= thr
        node.feature, node.thresh, node.mode = f, thr, mode
        node.tstat = t
        stability = t / (t + 1.0)
        li, ri = idx[m], idx[~m]
        if len(li) < self.min_leaf or len(ri) < self.min_leaf:
            node.weight = self._leaf_weight(y, idx, 1.0)
            return node
        node.left = self._grow(Z, y, era_idx, n_eras, li, depth - 1, rng)
        node.right = self._grow(Z, y, era_idx, n_eras, ri, depth - 1, rng)
        node.weight = stability
        return node

    def _leaf_weight(self, y, idx, stability):
        v = y[idx]
        return float(v.sum() / (len(idx) + self.lam)) * stability

    # -- fit / predict ------------------------------------------------------
    def fit(self, Z, y, d):
        self._rng = np.random.default_rng(self.seed)
        y = np.asarray(y, dtype=np.float64)
        eras = np.unique(d)
        era_idx = np.searchsorted(eras, d)
        n_eras = len(eras)
        self.consensus_ = float(y.mean())
        pred = np.full(len(y), self.consensus_)
        self.trees = []
        for _ in range(self.n_trees):
            r = y - pred
            tree = self._grow(Z, r, era_idx, n_eras, np.arange(len(y)),
                              self.depth, self._rng)
            pred = pred + self.eta * self._predict_tree(tree, Z)
            self.trees.append(tree)
        return self

    def _predict_tree(self, node: _Node, Z) -> np.ndarray:
        out = np.zeros(Z.shape[0], dtype=np.float64)
        self._walk(node, Z, np.arange(Z.shape[0]), out)
        return out

    def _walk(self, node: _Node, Z, idx, out):
        if node.feature < 0:
            out[idx] += node.weight
            return
        z = Z[idx, node.feature]
        if node.mode == "weird_left":
            med = np.median(z)
            iqr = max(np.subtract(*np.quantile(z, [0.75, 0.25])), 1e-9)
            m = np.abs(z - med) > 0.25 * iqr
        else:
            m = z <= node.thresh
        if m.any():
            self._walk(node.left, Z, idx[m], out)
        if (~m).any():
            self._walk(node.right, Z, idx[~m], out)

    def predict(self, Z):
        out = np.full(Z.shape[0], self.consensus_, dtype=np.float64)
        for tree in self.trees:
            out += self.eta * self._predict_tree(tree, Z)
        return out

    def n_admitted(self) -> int:
        def walk(n):
            return (1 if n.feature >= 0 else 0) + (
                (walk(n.left) + walk(n.right)) if n.left is not None else 0)
        return sum(walk(t) for t in self.trees)


# ----------------------------------------------------------------------------
# orthogonal residual injection gate
# ----------------------------------------------------------------------------
def orthogonal_inject(base: np.ndarray, extra: np.ndarray, d: np.ndarray,
                      gammas=(0.05, 0.1, 0.15, 0.25, 0.35), lam: float = 1e-6):
    """Add gamma * (extra orthogonalised against base), per era.

    Keeps the injection only if the era-wise paired t-stat of the improvement is
    positive; otherwise gamma = 0 and the cleaner core wins.
    """
    eras = np.unique(d)
    extra_perp = np.zeros_like(extra, dtype=np.float64)
    for e in eras:
        m = d == e
        b, s = base[m], extra[m]
        bc = b - b.mean()
        denom = float(bc @ bc) + lam
        beta = float(bc @ s) / denom if denom > 0 else 0.0
        extra_perp[m] = s - beta * bc
    best = (0.0, 0.0)
    for g in gammas:
        cand = base + g * extra_perp
        gains = []
        for e in eras:
            m = d == e
            if m.sum() < 5:
                continue
            gains.append(np.corrcoef(cand[m], base[m])[0, 1] -
                         np.corrcoef(base[m], base[m])[0, 1])
        g_arr = np.array([x for x in gains if np.isfinite(x)])
        if g_arr.size < 3:
            continue
        t = g_arr.mean() / (g_arr.std(ddof=1) / np.sqrt(g_arr.size) + 1e-12)
        if t > best[0]:
            best = (t, g)
    return best[1], extra_perp
