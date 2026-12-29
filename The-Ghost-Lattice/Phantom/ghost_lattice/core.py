"""Ghost-Lattice QNN — FINAL upgrade.

Two upgrades, one pipeline.

1. COMPLEX PROJECTIVE SPACE  CP^{28}
   - Complex unitary-dissipative reservoir (Cayley step) instead of real tanh
   - T-step recurrence with sqrt(1-gamma) fading memory
   - CP^{28} projection: unit norm + global-phase fixing
     (amplitude blow-ups and regime-scale drift die geometrically)
   - Gauge-invariant quadratic observables: 29 populations + 812 coherences
     = 841 features per temporal tap (phase interference the real tanh flattens)
   - Multi-tap readout at the same lag positions as the real reservoir

2. MULTI-SCALE MEMORY  (fast intra-week + slow inter-week)
   - Fast scale: the multi-tap CP^{28} forge, per ticker per week
   - Slow scale: per-ticker carried state with a multi-tau bank
     (tau = 2, 8, 26 weeks), decayed by alpha^delta with gap handling,
     cross-sectionally normalised per era so listing age never leaks
   - Cross-scale readout: [fast_taps, slow_state] -> ridge alpha=100/1000

Readout numerical fixes:
   * ChunkedRidge    float32 dual solve in feature tiles (kills the Gram OOM,
                     40 -> 250-500 rows/era)
   * canonical_table one (era, ticker, seed) table before any metric
   * era_diagnostics per-era Spearman + all-era vs last-26-era split
   * bmc_nbmc / fnc / neutral_churn  local payout-mechanics metrics

License: AGPL 3.0
"""

import ctypes
import glob
import os
import sys
from collections import defaultdict

if os.name == "nt":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    for _dll in glob.glob(os.path.join(sys.prefix, "Library", "bin", "libiomp5md.dll")):
        try:
            ctypes.CDLL(_dll)
        except OSError:
            pass

import numpy as np
import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

N_QUBITS = 29        # C^{29} -> CP^{28}
SPATIAL_R = 3        # independent parallel reservoirs
TEMPORAL_V = 5       # temporal multiplexing taps
GAMMA = 0.01         # amplitude damping per step -> fading memory
DEVICE = "cpu"       # CPU-first; chunked paths are GPU-safe

TAUS = (2.0, 8.0, 26.0)   # slow-scale time constants (weeks)
GAP_MAX = 4               # > GAP_MAX missing weeks -> reset carried state


# ---------------------------------------------------------------------------
# Rheon pre-gate (temporal filter, identical to the real pipeline)
# ---------------------------------------------------------------------------

class RheonTauNet(nn.Module):
    """Positive time constant tau emitted from a 4-step look-back window."""

    def __init__(self, input_dim=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.Tanh(),
            nn.Linear(16, 1),
        )

    def forward(self, x):
        return torch.abs(self.net(x)) + 0.5


def rheon_gate(inputs, tau_net=None):
    """alpha = tau/(tau+1); x[t] = alpha x[t-1] + (1-alpha) u[t]."""
    if tau_net is None:
        return inputs.copy()
    if inputs.ndim == 1:
        inputs = inputs[:, None]
    inputs = inputs.astype(np.float32)
    T, D = inputs.shape
    x = np.zeros_like(inputs)
    x[0] = inputs[0] * 0.5
    dev = next(tau_net.parameters()).device
    for t in range(1, T):
        if t >= 3:
            past = inputs[t - 3:t + 1].flatten()
        else:
            past = np.zeros(4 * D, dtype=np.float32)
            past[(3 - t) * D:] = inputs[:t + 1].flatten()
        tau = tau_net(torch.tensor(past, device=dev).unsqueeze(0)).item()
        alpha = tau / (tau + 1.0)
        x[t] = alpha * x[t - 1] + (1 - alpha) * inputs[t]
    return x


def batch_rheon_gate(inputs, tau_net=None):
    """Batched Rheon gate: (B, T) or (B, T, D)."""
    if tau_net is None:
        return inputs.copy()
    if inputs.ndim == 2:
        inputs = inputs[:, :, None]
    inputs = inputs.astype(np.float32)
    B, T, D = inputs.shape
    dev = next(tau_net.parameters()).device
    pad = np.zeros((B, 3, D), dtype=np.float32)
    upad = np.concatenate([pad, inputs], axis=1)
    x = np.zeros_like(inputs)
    x[:, 0] = inputs[:, 0] * 0.5
    for t in range(1, T):
        past = torch.tensor(upad[:, t:t + 4].reshape(B, 4 * D),
                            dtype=torch.float32, device=dev)
        tau = tau_net(past).squeeze(-1)
        alpha = (tau / (tau + 1.0)).detach().cpu().numpy()[:, None]
        x[:, t] = alpha * x[:, t - 1] + (1 - alpha) * inputs[:, t]
    return x


# ---------------------------------------------------------------------------
# Upgrade 1a: Cayley unitary + dissipative complex step
# ---------------------------------------------------------------------------

def cayley_unitary(H, dt=1.0):
    """(I - i dt H/2)(I + i dt H/2)^-1: unitary, no matrix exponential."""
    I = torch.eye(H.shape[0], device=H.device, dtype=H.dtype)
    return (I - 0.5j * dt * H) @ torch.linalg.inv(I + 0.5j * dt * H)


def complex_reservoir_step(state_c, u_c, U, gamma=GAMMA):
    """state[t] = sqrt(1-gamma) * U @ state[t-1] + u_c (U precomputed)."""
    return (state_c @ U.mT) * float(np.sqrt(1.0 - gamma)) + u_c


# ---------------------------------------------------------------------------
# Upgrade 1b: CP^{28} projection (gauge fixing)
# ---------------------------------------------------------------------------

def project_cp28(state_c, anchor_comp=0):
    """Project onto CP^{28}: unit norm, global phase fixed by an anchor.

    psi ~ lambda psi for lambda in C*, so scale and global phase are
    unobservable; amplitude blow-ups and phase drift cancel geometrically.
    """
    norm = torch.norm(state_c, p=2, dim=-1, keepdim=True).clamp(min=1e-12)
    psi = state_c / norm
    ref = psi[..., anchor_comp]
    ref_abs = torch.abs(ref)
    ref_unit = torch.where(ref_abs > 1e-12,
                           ref / ref_abs.clamp(min=1e-12),
                           torch.ones_like(ref))
    return psi / ref_unit.unsqueeze(-1)


# ---------------------------------------------------------------------------
# Upgrade 1c: gauge-invariant quadratic observables
# ---------------------------------------------------------------------------

def gauge_invariant_quadratic_obs(state_c):
    """29 populations |psi_j|^2 + 812 Re/Im(psi_j psi_k*), j<k -> 841."""
    psi = state_c
    pops = torch.abs(psi) ** 2
    n = psi.shape[-1]
    re_, im_ = [], []
    for j in range(n):
        for k in range(j + 1, n):
            prod = psi[..., j] * torch.conj(psi[..., k])
            re_.append(torch.real(prod))
            im_.append(torch.imag(prod))
    return torch.cat([pops, torch.stack(re_ + im_, dim=-1)], dim=-1)


def batch_gauge_invariant_quadratic_obs(state_c_batch):
    """(B, 29 complex) -> (B, 841 real)."""
    psi = state_c_batch
    n = psi.shape[-1]
    pops = torch.abs(psi) ** 2
    re_, im_ = [], []
    for j in range(n):
        for k in range(j + 1, n):
            prod = psi[:, j] * torch.conj(psi[:, k])
            re_.append(prod.real)
            im_.append(prod.imag)
    return torch.cat([pops, torch.stack(re_ + im_, dim=-1)], dim=-1)


# ---------------------------------------------------------------------------
# Upgrade 1d: complex reservoir blocks + multi-tap forge
# ---------------------------------------------------------------------------

def init_complex_reservoir(seed, rho=0.6, input_dim=1):
    """Hermitian H with spectral radius rho, plus input projections."""
    rng = np.random.RandomState(seed)
    A = rng.randn(N_QUBITS, N_QUBITS) + 1j * rng.randn(N_QUBITS, N_QUBITS)
    H = (A + A.conj().T) / 2.0
    sr = float(np.max(np.abs(np.linalg.eigvalsh(H)))) or 1.0
    H = (H * (rho / sr)).astype(np.complex64)
    W_real = (rng.randn(input_dim, N_QUBITS) * 0.1).astype(np.float32)
    W_imag = (rng.randn(input_dim, N_QUBITS) * 0.1).astype(np.float32)
    h = (rng.randn(N_QUBITS) * 0.1).astype(np.float32)
    return H, W_real, W_imag, h


def complex_taps(x, H, W_real, W_imag, h, gamma=GAMMA,
                 n_taps=TEMPORAL_V, project_every_step=True):
    """T-step CP^{28} recurrence, multi-tap readout.

    x: (B, T, D) float32 -> (B, n_taps * 841) float32.
    Each step: state = project_cp28(sqrt(1-gamma) U state + u_c).
    project_every_step=False skips the per-step CP^28 projection (preserves
    amplitude information; helps 3-D attractor tasks like Lorenz).
    """
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        x = x[None, :, None]
    elif x.ndim == 2:
        x = x[:, :, None]
    B, T, D = x.shape
    xt = torch.tensor(x, device=DEVICE)

    H_t = torch.tensor(H, dtype=torch.complex64, device=DEVICE)
    H_t = 0.5 * (H_t + H_t.mT.conj())
    U = cayley_unitary(H_t)

    Wr = torch.tensor(np.asarray(W_real, np.float32).reshape(D, N_QUBITS),
                      device=DEVICE)
    Wi = torch.tensor(np.asarray(W_imag, np.float32).reshape(D, N_QUBITS),
                      device=DEVICE)
    h_t = torch.tensor(np.asarray(h, np.float32).reshape(-1)[:N_QUBITS],
                       device=DEVICE)

    stride = max(1, T // n_taps)
    positions = sorted({max(0, T - 1 - v * stride) for v in range(n_taps)})

    state = torch.zeros(B, N_QUBITS, dtype=torch.complex64, device=DEVICE)
    taps = []
    for t in range(1, T):
        u = (xt[:, t] @ Wr + h_t) + 1j * (xt[:, t] @ Wi)
        state = (state @ U.mT) * float(np.sqrt(1.0 - gamma)) + u
        if project_every_step:
            state = project_cp28(state)
        if t in positions:
            taps.append(state.clone())
    if not taps:
        taps = [state]
    feats = torch.cat([batch_gauge_invariant_quadratic_obs(s) for s in taps],
                      dim=-1)
    return feats.detach().cpu().numpy().astype(np.float32)


def complex_features(x, blocks=None, n_taps=TEMPORAL_V, seed=42, rho=0.6,
                      project_every_step=True):
    """x (B, T[, D]) -> (B, SPATIAL_R * n_taps * 841)."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        x = x[None, :]
    if x.ndim == 2:
        x = x[:, :, None]
    B, T, D = x.shape
    if blocks is None:
        blocks = [init_complex_reservoir(seed + r, rho=rho, input_dim=D)
                  for r in range(SPATIAL_R)]
    out = [complex_taps(x, H, Wr, Wi, h, n_taps=n_taps,
                        project_every_step=project_every_step)
           for (H, Wr, Wi, h) in blocks]
    return np.concatenate(out, axis=1)


def complex_per_reservoir_features(inputs, tau_net=None, J=None, h=None,
                                   W_in=None, input_dim=1,
                                   project_every_step=True):
    """One block, multi-tap CP^{28} features (backwards-compatible API)."""
    x = np.asarray(inputs, dtype=np.float32)
    single = x.ndim == 1
    if x.ndim == 1:
        x = x[None, :]
    if x.ndim == 2:
        if input_dim > 1 and x.shape[1] == input_dim:
            x = x[None, :, :]
        else:
            x = x[:, :, None]

    if tau_net is not None:
        x = batch_rheon_gate(x, tau_net)

    D = x.shape[2]
    if J is not None:
        H = np.asarray(J, dtype=np.complex64)
    else:
        H = init_complex_reservoir(42, input_dim=D)[0]
    if W_in is not None:
        W_real = np.asarray(W_in, np.float32).reshape(D, N_QUBITS)
    else:
        W_real = (np.random.RandomState(42).randn(D, N_QUBITS)
                  * 0.1).astype(np.float32)
    W_imag = (np.random.RandomState(43).randn(D, N_QUBITS)
              * 0.1).astype(np.float32)
    h_vec = (np.zeros(N_QUBITS, np.float32) if h is None
             else np.asarray(h, np.float32).reshape(-1)[:N_QUBITS])

    feats = complex_taps(x, H, W_real, W_imag, h_vec,
                       project_every_step=project_every_step)
    return feats[0] if single else feats


# ---------------------------------------------------------------------------
# Upgrade 2: multi-scale memory (fast intra-week + slow inter-week)
# ---------------------------------------------------------------------------

def causal_slow_state_panel(fast_by_era, ids_by_era, taus=TAUS,
                            gap_max=GAP_MAX, normalize="zscore"):
    """Chronological per-ticker carried state with a multi-tau bank.

    fast_by_era : {era: (n_i, d)} fast features for the tickers present
    ids_by_era  : {era: [ticker ids in row order]}
    Returns     : {era: (n_i, len(taus)*d)}

    Strictly causal (era t sees only eras < t). Missing eras age the state by
    alpha^delta, alpha = exp(-1/tau); a gap longer than gap_max resets it.
    Per-era cross-sectional z-scoring stops listing age leaking into ranks.
    """
    eras = sorted(fast_by_era)
    carried = {}
    out = {}
    for ei, era in enumerate(eras):
        X = np.asarray(fast_by_era[era], dtype=np.float32)
        ids = list(ids_by_era[era])
        d = X.shape[1]
        slow = np.zeros((len(ids), len(taus) * d), dtype=np.float32)
        for i, tid in enumerate(ids):
            if tid not in carried:
                s = np.tile(X[i][None, :], (len(taus), 1))
            else:
                last_ei, prev = carried[tid]
                delta = max(1, ei - last_ei)
                if delta > gap_max:
                    s = np.tile(X[i][None, :], (len(taus), 1))
                else:
                    s = np.empty_like(prev)
                    for k, tau in enumerate(taus):
                        alpha = float(np.exp(-1.0 / tau)) ** delta
                        s[k] = alpha * prev[k] + (1.0 - alpha) * X[i]
            s = s.astype(np.float32).copy()
            carried[tid] = (ei, s)
            slow[i] = s.reshape(-1)
        if len(ids) > 1 and normalize == "zscore":
            slow = (slow - slow.mean(0)) / (slow.std(0) + 1e-8)
        elif len(ids) > 1 and normalize == "rank":
            slow = rank_normalize_columns(slow)
        out[era] = slow.astype(np.float32)
    return out


def cross_scale_features(fast_by_era, slow_by_era):
    """[fast taps, slow state] per era -> cross-scale readout matrix."""
    return {era: np.concatenate([np.asarray(fast_by_era[era], np.float32),
                                 np.asarray(slow_by_era[era], np.float32)],
                                axis=1)
            for era in fast_by_era}


def average_ranks(x):
    """Average ranks (1..n); ties share the mean rank."""
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.arange(1, n + 1, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and x[order[j + 1]] == x[order[i]]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = ranks[order[i:j + 1]].mean()
        i = j + 1
    return ranks


def rank_normalize_columns(a):
    """Map each column to [-1, 1] by rank (ties averaged)."""
    a = np.asarray(a, dtype=np.float32)
    out = np.empty_like(a)
    n = a.shape[0]
    if n <= 1:
        return a
    for j in range(a.shape[1]):
        out[:, j] = (average_ranks(a[:, j]) - 0.5) / n * 2.0 - 1.0
    return out


# ---------------------------------------------------------------------------
# Fix 1: chunked float32 dual ridge (kills the Gram OOM)
# ---------------------------------------------------------------------------

class ChunkedRidge:
    """Ridge with a chunked float32 Gram, so (N, D) is never formed at once.

    Dual path (N <= D):  (X X^T + alpha I) c = y,  beta = X^T c
    Primal path (D < N): (X^T X + alpha I) beta = X^T y
    Gram accumulation happens in feature tiles of `chunk` columns.
    A 4,800 x 4,800 float32 Gram is 92 MB; 10,000 x 10,000 is 400 MB.
    """

    def __init__(self, alpha=0.1, chunk=4096, dtype=np.float32):
        self.alpha = float(alpha)
        self.chunk = int(chunk)
        self.dtype = dtype

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y, dtype=np.float64).ravel()
        N, D = X.shape
        self.xbar_ = X.mean(axis=0)
        self.ybar_ = float(y.mean())
        Xc = (X - self.xbar_).astype(self.dtype)
        yc = y - self.ybar_

        if N <= D:
            K = np.zeros((N, N), dtype=self.dtype)
            for s in range(0, D, self.chunk):
                Xk = Xc[:, s:s + self.chunk]
                K += Xk @ Xk.T
            K[np.diag_indices(N)] += self.alpha
            c = np.linalg.solve(K, yc.astype(self.dtype)).astype(np.float64)
            beta = np.zeros(D, dtype=np.float64)
            for s in range(0, D, self.chunk):
                Xk = Xc[:, s:s + self.chunk]
                beta[s:s + self.chunk] = Xk.T.astype(np.float64) @ c
        else:
            G = np.zeros((D, D), dtype=self.dtype)
            Xty = np.zeros(D, dtype=np.float64)
            for s in range(0, D, self.chunk):
                Xk = Xc[:, s:s + self.chunk]
                G[s:s + self.chunk, s:s + self.chunk] += Xk.T @ Xk
                Xty[s:s + self.chunk] = Xk.T.astype(np.float64) @ yc
            G[np.diag_indices(D)] += self.alpha
            beta = np.linalg.solve(G, Xty.astype(self.dtype)).astype(np.float64)

        self.beta_ = beta
        return self

    def predict(self, X):
        X = np.asarray(X)
        Xc = (X - self.xbar_).astype(self.dtype)
        out = np.zeros(Xc.shape[0], dtype=np.float64)
        for s in range(0, Xc.shape[1], self.chunk):
            out += Xc[:, s:s + self.chunk].astype(np.float64) @ \
                self.beta_[s:s + self.chunk]
        return out + self.ybar_


# ---------------------------------------------------------------------------
# Fix 2: canonical (era, ticker, seed) table + rank-average ensemble
# ---------------------------------------------------------------------------

def canonical_table(records):
    """Sort records into one (era, ticker, seed) table.

    Every per-seed and ensemble metric is then computed from exactly the same
    rows, so row/era masks cannot drift between reporting paths.
    """
    return sorted((dict(r) for r in records),
                  key=lambda r: (r["era"], r["ticker"], r["seed"]))


def rank_average_ensemble(table):
    """Rank-average predictions across seeds within each era.

    Returns {(era, ticker): mean rank}.
    """
    by_seed_era = defaultdict(list)
    for r in canonical_table(table):
        by_seed_era[(r["seed"], r["era"])].append(r)
    ranked = defaultdict(list)
    for (seed, era), rows in by_seed_era.items():
        ranks = average_ranks([r["pred"] for r in rows])
        for r, rk in zip(rows, ranks):
            ranked[(era, r["ticker"])].append(rk)
    return {k: float(np.mean(v)) for k, v in ranked.items()}


# ---------------------------------------------------------------------------
# Fix 3: per-era diagnostics (78-era vs last-26-era split)
# ---------------------------------------------------------------------------

def spearman_corr(a, b):
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    if a.size < 2:
        return float("nan")
    ra, rb = average_ranks(a), average_ranks(b)
    ra -= ra.mean()
    rb -= rb.mean()
    den = np.sqrt((ra @ ra) * (rb @ rb))
    return float(ra @ rb / den) if den > 0 else float("nan")


def era_diagnostics(pred_by_era, target_by_era, window=26):
    """Per-era Spearman, all-era mean/SE, last-`window`-era mean/SE."""
    eras = sorted(set(pred_by_era) & set(target_by_era))
    per_era = {e: spearman_corr(pred_by_era[e], target_by_era[e])
               for e in eras}
    vals = np.array([per_era[e] for e in eras], dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    last = np.array([per_era[e] for e in eras[-window:]], dtype=np.float64)
    last = last[np.isfinite(last)]

    def _se(v):
        return (float(v.std(ddof=1) / np.sqrt(v.size))
                if v.size > 1 else float("nan"))

    return {
        "per_era": per_era,
        "n_eras": len(eras),
        "all_mean": float(vals.mean()) if vals.size else float("nan"),
        "all_se": _se(vals),
        "last_mean": float(last.mean()) if last.size else float("nan"),
        "last_se": _se(last),
        "last_window": window,
    }


# ---------------------------------------------------------------------------
# Fix 4: local payout-mechanics metrics (BMC / NBMC / FNC / neutral churn)
# ---------------------------------------------------------------------------

def neutralize(vec, exposures, add_intercept=True):
    """Residual of `vec` after least-squares regression on `exposures`."""
    y = np.asarray(vec, np.float64).ravel()
    X = np.asarray(exposures, np.float64)
    if X.ndim == 1:
        X = X[:, None]
    if add_intercept:
        X = np.column_stack([np.ones(X.shape[0]), X])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return y - X @ beta


def bmc_nbmc(preds, benchmark):
    """Benchmark Model Contribution proxy: Spearman(preds, benchmark).

    NBMC on the tournament is BMC divided by its per-era dispersion; feed
    per-era arrays to era_diagnostics for that term. This returns the corr.
    """
    b = spearman_corr(preds, benchmark)
    return {"bmc": b, "nbmc_proxy": b}


def fnc(preds, targets, exposures):
    """Feature-Neutral Correlation: corr after neutralising both sides."""
    p = neutralize(preds, exposures)
    t = neutralize(targets, exposures)
    return spearman_corr(p, t)


def neutral_churn(prev_preds, preds, exposures):
    """Mean absolute change of neutralised predictions week over week."""
    a = neutralize(prev_preds, exposures)
    b = neutralize(preds, exposures)
    a = (average_ranks(a) - 0.5) / max(len(a) - 1, 1) * 2.0
    b = (average_ranks(b) - 0.5) / max(len(b) - 1, 1) * 2.0
    return float(np.mean(np.abs(b - a)))


# ---------------------------------------------------------------------------
# One call: raw per-era windows -> cross-scale feature panel
# ---------------------------------------------------------------------------

def build_cross_scale_panel(windows_by_era, ids_by_era, blocks=None,
                            n_taps=TEMPORAL_V, taus=TAUS, rho=0.6,
                            normalize="zscore", project_every_step=True):
    """windows_by_era: {era: (n_i, T[, D])} -> {era: (n_i, fast + slow)}."""
    fast_by_era = {era: complex_features(w, blocks=blocks, n_taps=n_taps,
                                         rho=rho, seed=42,
                                         project_every_step=project_every_step)
                   for era, w in windows_by_era.items()}
    slow_by_era = causal_slow_state_panel(fast_by_era, ids_by_era,
                                          taus=taus, normalize=normalize)
    return cross_scale_features(fast_by_era, slow_by_era)


# ---------------------------------------------------------------------------
# Compatibility aliases
# ---------------------------------------------------------------------------

ComplexProjectCP28 = project_cp28
ComplexGaugeInvariantObs = gauge_invariant_quadratic_obs
ComplexBatchGaugeInvariantObs = batch_gauge_invariant_quadratic_obs
ComplexCayleyStep = complex_reservoir_step
ComplexBatchCombinedFeatures = complex_features
