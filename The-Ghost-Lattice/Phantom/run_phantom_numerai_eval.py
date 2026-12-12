#!/usr/bin/env python3
"""Numerai v6 temporal evaluation for the Ghost-Lattice QNN (Phantom build).

One run answers three questions on the real Numerai v6.0 `small` snapshot:

    1. Projection ON vs OFF.  The CP^{28} complex reservoir is featurised
       twice from exactly the same windows -- once with the per-step CP^{28}
       projection (`project_every_step=True`) and once without -- and both are
       scored on the same 60 test eras.
    2. CWMM.  Numerai's real meta model is not shipped in the snapshot, so
       the correlation is measured against a *meta-model proxy*: a ridge
       regression on the raw features, fit on the readout rows.  Every table
       labels it CWMM*.
    3. FNC.  Predictions and targets are neutralised against the 100 raw
       feature exposures per era before the Spearman is taken.

Temporal split (strictly forward in time):

    READOUT : train_2016-2018 + validation_2019-2024   (<= 2022-12-31)
    ALPHA   : validation_2019-2024                      (> 2022-12-31)
    TEST    : validation_2024-2026                       (holdout)

ALPHA is only used to pick the ridge alpha via exact leave-one-out error
(no test data touches it).  The readout rows are capped and spread over eras;
the test set is 60 eras.

The small snapshots hold ~2.9M rows, far beyond an 8 GB machine, so the
loader works on a bounded oven of tickers.  Each row's temporal window is
that ticker's previous TIMESTEPS appearances, so the look-back is causal and
never crosses tickers.  Features are built in small chunks and never
materialised as one matrix: the ridge Gram is accumulated pass by pass.

Usage:
    python run_phantom_numerai_eval.py            # full run
    python run_phantom_numerai_eval.py --quick    # smoke test
    python run_phantom_numerai_eval.py --no-old   # skip the old baseline
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import ghost_lattice.core as ph  # Phantom: CP^28 complex + multi-scale

# Old (real tanh / Volterra) pipeline, loaded under an isolated module name
# so its module-level `ghost_lattice` package does not shadow Phantom's.
OLD_CORE_PATH = HERE.parent / "code" / "ghost_lattice" / "core.py"


def _load_old_core():
    import importlib.util as ilu

    spec = ilu.spec_from_file_location("ghost_lattice_old_core",
                                        OLD_CORE_PATH)
    mod = ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DATA_ROOT = HERE.parents[1] / "data" / "Numerai" / "v6.0"
TRAIN_FILE = "train_2016-2018_small.parquet"
GA_FILE = "validation_2019-2024_small.parquet"
TEST_FILE = "validation_2024-2026_small.parquet"
TARGET_COL = "target_jupiter_60"
ID_COLS = ("numerai_ticker", "data_type", "date")

ALPHA_GRID = (0.1, 1.0, 10.0, 100.0, 1000.0)
GA_FIT_END = np.datetime64("2022-12-31", "D")

TIMESTEPS = ph.TEMPORAL_V            # eras per temporal window
N_TICKERS = 320                      # default bounded oven of tickers
ROWS_READOUT = 2400
N_TEST_ERAS = 60
TEST_ROWS_PER_ERA = 40
FEAT_CHUNK = 160


# ---------------------------------------------------------------------------
# Data: bounded ticker slice
# ---------------------------------------------------------------------------

def feature_list(root: Path) -> List[str]:
    """The `small` feature set, restricted to columns present everywhere."""
    import pyarrow.parquet as pq

    meta = json.loads((root / "features.json").read_text(encoding="utf-8"))
    declared = list(meta.get("feature_sets", {}).get("small", []))
    if not declared:
        raise KeyError("features.json has no `small` feature set")
    present: Optional[set] = None
    for fn in (TRAIN_FILE, GA_FILE, TEST_FILE):
        names = set(pq.ParquetFile(root / fn).schema_arrow.names)
        present = names if present is None else (present & names)
    drop = set(ID_COLS) | {TARGET_COL}
    keep = [c for c in declared if c in present and c not in drop]
    if not keep:
        raise KeyError("no declared `small` features found in the snapshots")
    return keep


def select_tickers(root: Path, n_tickers: int) -> List[str]:
    """Tickers appearing in the most rows across all three snapshots."""
    import pyarrow.parquet as pq
    from collections import Counter

    seen: Counter = Counter()
    for fn in (TRAIN_FILE, GA_FILE, TEST_FILE):
        tbl = pq.ParquetFile(root / fn).read(columns=["numerai_ticker"])
        vals = tbl.column("numerai_ticker").to_pandas().to_numpy()
        uniq, counts = np.unique(vals, return_counts=True)
        seen.update(dict(zip(uniq.tolist(), counts.tolist())))
        del tbl, vals
        gc.collect()
    ranked = sorted(seen.items(), key=lambda kv: (-kv[1], kv[0]))
    chosen = [t for t, _ in ranked[:n_tickers]]
    print(f"  ticker oven: {len(chosen)} tickers "
          f"(median {np.median([c for _, c in ranked[:n_tickers]]):.0f} rows)",
          flush=True)
    return chosen


def load_slice(root: Path, filename: str, features: Sequence[str],
                tickers: Sequence[str], target: str = TARGET_COL):
    """Stream a snapshot row group by row group, keep only `tickers`.

    Returns (X float32, y float32, dates datetime64[D], tickers object array)
    in parquet order.
    """
    import pyarrow.parquet as pq

    wanted = np.asarray(sorted(set(tickers)))
    pf = pq.ParquetFile(root / filename)
    cols = ["date", "numerai_ticker"] + list(features) + [target]
    xs, ys, ds, ts = [], [], [], []
    for i in range(pf.num_row_groups):
        tbl = pf.read_row_group(i, columns=cols)
        tick = tbl.column("numerai_ticker").to_pandas().to_numpy()
        mask = np.isin(tick, wanted)
        if not mask.any():
            del tbl
            continue
        import pyarrow as pa
        tab = tbl.filter(pa.array(mask))
        xt = np.empty((tab.num_rows, len(features)), dtype=np.float32)
        for j, col in enumerate(features):
            xt[:, j] = tab.column(col).to_numpy(zero_copy_only=False)
        d = pd.to_datetime(
            tab.column("date").to_pandas()).values.astype("datetime64[D]")
        y = np.asarray(tab.column(target).to_numpy(zero_copy_only=False),
                       dtype=np.float32)
        t = tab.column("numerai_ticker").to_pandas().to_numpy()
        xs.append(xt)
        ys.append(y)
        ds.append(d)
        ts.append(t)
        del tbl, tab, tick
        gc.collect()
    X = np.concatenate(xs, axis=0)
    y = np.concatenate(ys, axis=0)
    dates = np.concatenate(ds, axis=0)
    tickers_arr = np.concatenate(ts, axis=0)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X, y, dates, tickers_arr


def ticker_windows(dates: np.ndarray, tickers: np.ndarray,
                    n_window: int) -> np.ndarray:
    """For each row, the indices of its ticker's previous `n_window` rows.

    Causal and ticker-local: the earliest available row is repeated when a
    ticker has fewer than `n_window` prior appearances.  Returns (N, n_window).
    """
    code, _ = pd.factorize(tickers)
    order = np.lexsort((dates, code))
    n = len(order)

    # predecessor of each row in its ticker's chronological chain: the row
    # before it in the lexsorted order, or -1 when it opens the ticker.
    # `prev` is indexed by position in the lexsorted order and holds the
    # predecessor's position (not its row id) -- mixing the two silently
    # corrupts every window, so it stays in position space until the end.
    prev = np.full(n, -1, dtype=np.int64)
    if n > 1:
        srt = code[order]
        same = srt[1:] == srt[:-1]
        prev[1:] = np.where(same, np.arange(n - 1), -1)

    # Walk the chain backwards for every row at once; a row that opens its
    # ticker repeats itself, matching the per-ticker padding above.  This is
    # the same window as the scalar loop but O(n * n_window) vectorised ops,
    # which is what makes a 1,000-ticker oven fit in time and memory.
    # start each row at its own position in the sorted order (not at its row
    # id -- those coincide only when the input is already sorted)
    pos_of_row = np.empty(n, dtype=np.int64)
    pos_of_row[order] = np.arange(n)
    cur = pos_of_row.copy()
    cols = []
    for _ in range(n_window):
        cols.append(cur)
        nxt = prev[cur]
        cur = np.where(nxt < 0, cur, nxt)
    positions = np.stack(cols[::-1], axis=1)
    return order[positions].astype(np.int32)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def _rank(a: np.ndarray) -> np.ndarray:
    return pd.Series(a).rank().to_numpy()


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3:
        return float("nan")
    ra, rb = _rank(a), _rank(b)
    if ra.std() < 1e-12 or rb.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def neutralize(vec: np.ndarray, exposures: np.ndarray) -> np.ndarray:
    """Residual of `vec` after least squares on `exposures` + intercept."""
    X = np.asarray(exposures, np.float64)
    X = np.column_stack([np.ones(X.shape[0]), X])
    y = np.asarray(vec, np.float64)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return y - X @ beta


def _stats(v: np.ndarray) -> Dict[str, float]:
    if v.size == 0:
        return {"mean": float("nan"), "std": float("nan"),
                "sharpe": float("nan"), "se": float("nan")}
    sd = float(v.std(ddof=1)) if v.size > 1 else 0.0
    return {
        "mean": float(v.mean()),
        "std": sd,
        "sharpe": float(v.mean() / sd) if sd > 0 else float("nan"),
        "se": float(sd / np.sqrt(v.size)),
    }


def summarize(dates: np.ndarray, preds: np.ndarray, y: np.ndarray,
              features: np.ndarray,
              meta_proxy: Optional[np.ndarray] = None) -> Dict[str, object]:
    """Per-era Spearman plus FNC and the CWMM proxy on the same eras."""
    corr, fnc, cwmm = [], [], []
    for d in np.unique(dates):
        m = dates == d
        if m.sum() < 3:
            continue
        corr.append(spearman(preds[m], y[m]))
        fnc.append(spearman(neutralize(preds[m], features[m]),
                            neutralize(y[m], features[m])))
        if meta_proxy is not None:
            cwmm.append(spearman(preds[m], meta_proxy[m]))
    c = np.asarray([v for v in corr if np.isfinite(v)])
    f = np.asarray([v for v in fnc if np.isfinite(v)])
    w = np.asarray([v for v in cwmm if np.isfinite(v)])
    return {
        "n_eras": int(c.size),
        "corr": _stats(c),
        "fnc": _stats(f),
        "cwmm_proxy": _stats(w),
        "per_era_corr": [round(float(v), 5) for v in c],
    }


# ---------------------------------------------------------------------------
# Streamed dual ridge: Gram accumulated pass by pass, never one big matrix
# ---------------------------------------------------------------------------

def _device() -> str:
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def dual_gram(gen_ro: Callable[[], Iterator[np.ndarray]],
                n_rows: int) -> Tuple["object", int]:
    """K = Phi Phi^T accumulated chunk by chunk; returns (K, dim)."""
    import torch

    dev = _device()
    K = None
    dim = 0
    offset = 0
    for chunk in gen_ro():
        x = torch.as_tensor(chunk, dtype=torch.float32, device=dev)
        if K is None:
            dim = x.shape[1]
            K = torch.zeros((n_rows, n_rows), dtype=torch.float32,
                             device=dev)
        stop = offset + x.shape[0]
        K[offset:stop, offset:stop] += x @ x.T
        offset = stop
        del x
    return K, dim


def choose_alpha(K, y: np.ndarray) -> Tuple[float, List[Dict[str, float]]]:
    """Exact leave-one-out error for each alpha on the readout rows."""
    import torch

    y_mean = float(np.mean(y))
    yt = torch.as_tensor(y - y_mean, dtype=torch.float32, device=K.device)
    table: List[Dict[str, float]] = []
    best_a, best_err = ALPHA_GRID[0], np.inf
    for a in ALPHA_GRID:
        A = K.clone()
        A.diagonal().add_(float(a))
        c = torch.linalg.solve(A, yt)
        Ainv = torch.linalg.inv(A)
        loo = c / Ainv.diagonal().clamp(min=1e-12)
        err = float((loo ** 2).mean().item())
        table.append({"alpha": a, "loo_mse": err})
        if np.isfinite(err) and err < best_err:
            best_a, best_err = a, err
    return best_a, table


def dual_weights(K, y: np.ndarray, alpha: float,
                 gen_ro: Callable[[], Iterator[np.ndarray]]):
    """w = Phi^T c, accumulated in a second featurisation pass."""
    import torch

    dev = K.device
    y_mean = float(np.mean(y))
    A = K.clone()
    A.diagonal().add_(float(alpha))
    c = torch.linalg.solve(
        A, torch.as_tensor(y - y_mean, dtype=torch.float32, device=dev))
    w = None
    offset = 0
    for chunk in gen_ro():
        x = torch.as_tensor(chunk, dtype=torch.float32, device=dev)
        if w is None:
            w = torch.zeros(x.shape[1], dtype=torch.float32, device=dev)
        stop = offset + x.shape[0]
        w += x.T @ c[offset:stop]
        offset = stop
        del x
    return w, y_mean


def predict_stream(w, y_mean: float,
                    gen_te: Callable[[], Iterator[np.ndarray]]) -> np.ndarray:
    import torch

    dev = w.device
    out = []
    for chunk in gen_te():
        x = torch.as_tensor(chunk, dtype=torch.float32, device=dev)
        out.append((x @ w).cpu().numpy())
        del x
    return np.concatenate(out) + y_mean


# ---------------------------------------------------------------------------
# Cross-scale (tau-bank) + seed ensemble, streamed era by era
#
# The readout panel with the slow block is 2,400 x 4 x 10,092 floats (~390 MB),
# which does not fit next to the parquet slices on an 8 GB machine with ~0.6 GB
# free.  So the panel is never materialised: each era is featurised, the slow
# state is advanced, and only that era's Gram block is retained.
# ---------------------------------------------------------------------------

SLOW_TAUS = tuple(ph.TAUS)
SLOW_GAP_MAX = int(getattr(ph, "GAP_MAX", 4))


class SlowCarry:
    """Era-at-a-time mirror of `ghost_lattice.causal_slow_state_panel`.

    Same update rule, same cold start, same gap reset, same per-era z-score;
    `_check_carry` asserts equality against the core implementation.
    """

    def __init__(self, taus=SLOW_TAUS, gap_max=SLOW_GAP_MAX,
                 normalize: str = "zscore"):
        self.taus = tuple(float(t) for t in taus)
        self.gap_max = int(gap_max)
        self.normalize = normalize
        self.carried: Dict[str, Tuple[int, np.ndarray]] = {}

    def step(self, era_index: int, ids: Sequence[str],
             F: np.ndarray) -> np.ndarray:
        X = np.asarray(F, dtype=np.float32)
        n, d = X.shape
        slow = np.zeros((n, len(self.taus) * d), dtype=np.float32)
        for i, tid in enumerate(ids):
            prev = self.carried.get(tid)
            if prev is None:
                s = np.tile(X[i][None, :], (len(self.taus), 1))
            else:
                last, prev_s = prev
                delta = max(1, era_index - last)
                if delta > self.gap_max:
                    s = np.tile(X[i][None, :], (len(self.taus), 1))
                else:
                    s = np.empty_like(prev_s)
                    for k, tau in enumerate(self.taus):
                        a = float(np.exp(-1.0 / tau)) ** delta
                        s[k] = a * prev_s[k] + (1.0 - a) * X[i]
            s = s.astype(np.float32).copy()
            self.carried[tid] = (era_index, s)
            slow[i] = s.reshape(-1)
        if n > 1 and self.normalize == "zscore":
            slow = (slow - slow.mean(0)) / (slow.std(0) + 1e-8)
        return slow.astype(np.float32)


def _check_carry(taus: Sequence[float], seed: int = 0) -> float:
    """Max |local carry - core causal_slow_state_panel| on a toy panel."""
    rng = np.random.default_rng(seed)
    n_eras, n_ids, d = 7, 9, 64
    ids = [f"T{i:02d}" for i in range(n_ids)]
    fast = {e: rng.standard_normal((n_ids, d)).astype(np.float32)
            for e in range(n_eras)}
    # drop a few tickers so cold start and re-entry are both exercised
    fast[2] = fast[2][:-3]
    fast[4] = fast[4][:-5]
    ids_by_era = {e: ids[:len(fast[e])] for e in fast}
    ref = ph.causal_slow_state_panel(fast, ids_by_era, taus=tuple(taus))

    carry = SlowCarry(taus=taus)
    worst = 0.0
    for ei, era in enumerate(sorted(fast)):
        got = carry.step(ei, ids_by_era[era], fast[era])
        worst = max(worst, float(np.max(np.abs(got - ref[era]))))
    return worst


def _sel_slices(sel_dates: np.ndarray) -> Dict[object, slice]:
    """{era: slice} for a selected row set already sorted by era."""
    eras, first = np.unique(sel_dates, return_index=True)
    out: Dict[object, slice] = {}
    for i, e in enumerate(eras):
        a = int(first[i])
        b = int(first[i + 1]) if i + 1 < len(eras) else len(sel_dates)
        out[e] = slice(a, b)
    return out


def era_blocks(src, feat, slow: bool, taus=SLOW_TAUS):
    """Yield (readout slice, panel block) for the selected rows, by era.

    src = (dates, X, window_idx, tickers, sel, sel_slices).  The slow state is
    advanced over every row of every era (it needs the whole cross-section),
    but only the selected rows are yielded.
    """
    dates, X, win, tickers, sel, sel_slices = src
    eras, inv = np.unique(dates, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    bounds = np.cumsum(np.bincount(inv))[:-1]
    groups = np.split(order, bounds) if len(bounds) else [order]

    pos = np.full(len(dates), -1, dtype=np.int64)
    pos[sel] = np.arange(len(sel))

    carry = SlowCarry(taus=taus) if slow else None
    for ei, era in enumerate(eras):
        sl = sel_slices.get(era)
        if sl is None:
            continue
        idx = groups[ei]
        keep = pos[idx] >= 0
        if not keep.any():
            continue
        if slow:
            F = feat(X[win[idx]])
            S = carry.step(ei, [tickers[i] for i in idx], F)
            block = np.concatenate([F, S], axis=1)[keep]
        else:
            block = feat(X[win[idx]][keep])
        if not np.array_equal(np.sort(pos[idx][keep]),
                              np.arange(sl.start, sl.stop)):
            raise RuntimeError("selected rows are not contiguous per era")
        yield sl, block


def evaluate_seeded(name: str, seeds: Sequence[int], ro_src, te_src,
                    y_ro: np.ndarray, y_te: np.ndarray,
                    d_te_sel: np.ndarray, X_te_sel: np.ndarray,
                    meta_proxy: Optional[np.ndarray], slow: bool,
                    project: bool, taus=SLOW_TAUS
                    ) -> Tuple[Dict[str, object], np.ndarray,
                               List[Dict[str, object]]]:
    """Fit one ridge readout per seed; score each and the rank ensemble."""
    import torch

    dev = _device()
    te_slices = _sel_slices(d_te_sel)
    per_seed: List[Dict[str, object]] = []
    preds: List[np.ndarray] = []

    for seed in seeds:
        t0 = time.time()

        def feat(W, _s=seed):
            return ph.complex_features(
                W, seed=_s, project_every_step=project).astype(np.float32)

        K = None
        for sl, block in era_blocks(ro_src, feat, slow, taus):
            x = torch.as_tensor(block, dtype=torch.float32, device=dev)
            if K is None:
                K = torch.zeros((len(y_ro), len(y_ro)), dtype=torch.float32,
                                 device=dev)
            K[sl, sl] += x @ x.T
            del x
        if K is None:
            raise RuntimeError("no readout blocks produced")

        alpha, table = choose_alpha(K, y_ro)
        y_mean = float(np.mean(y_ro))
        A = K.clone()
        A.diagonal().add_(float(alpha))
        c = torch.linalg.solve(
            A, torch.as_tensor(y_ro - y_mean, dtype=torch.float32, device=dev))
        del K, A
        gc.collect()

        w = None
        dim = 0
        for sl, block in era_blocks(ro_src, feat, slow, taus):
            x = torch.as_tensor(block, dtype=torch.float32, device=dev)
            if w is None:
                dim = int(x.shape[1])
                w = torch.zeros(dim, dtype=torch.float32, device=dev)
            w += x.T @ c[sl]
            del x

        pred = np.empty(len(y_te), dtype=np.float64)
        for sl, block in era_blocks(te_src, feat, slow, taus):
            x = torch.as_tensor(block, dtype=torch.float32, device=dev)
            pred[sl] = (x @ w).cpu().numpy()
            del x
        pred += y_mean
        del w, c
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        s = summarize(d_te_sel, pred, y_te, X_te_sel, meta_proxy)
        s["alpha"] = alpha
        s["alpha_curve"] = table
        s["feature_dim"] = dim
        s["seed"] = int(seed)
        s["seconds"] = round(time.time() - t0, 1)
        per_seed.append(s)
        preds.append(pred)
        print(f"  {name} seed {seed:<4} era-mean {s['corr']['mean']:+.4f} "
              f"sharpe {s['corr']['sharpe']:+.2f} "
              f"FNC {s['fnc']['mean']:+.4f} "
              f"CWMM* {s['cwmm_proxy']['mean']:+.4f} "
              f"(alpha {alpha:g}, dim {dim}, {s['seconds']:.0f}s)", flush=True)

    if len(preds) == 1:
        ens = preds[0]
    else:
        ens = np.zeros(len(y_te), dtype=np.float64)
        for sl in te_slices.values():
            r = np.stack([ph.average_ranks(p[sl]) for p in preds], axis=0)
            ens[sl] = r.mean(axis=0)
    s = summarize(d_te_sel, ens, y_te, X_te_sel, meta_proxy)
    s["seeds"] = [int(v) for v in seeds]
    s["note"] = "ensemble = per-era rank average across seeds"
    print(f"  {name} ENSEMBLE({len(seeds)}) era-mean {s['corr']['mean']:+.4f} "
          f"sharpe {s['corr']['sharpe']:+.2f} FNC {s['fnc']['mean']:+.4f} "
          f"CWMM* {s['cwmm_proxy']['mean']:+.4f}", flush=True)
    return s, ens, per_seed


# ---------------------------------------------------------------------------
# Feature builders (chunk generators, each call re-yields)
# ---------------------------------------------------------------------------

def phantom_featurizer(windows: np.ndarray, project: bool):
    def gen():
        for s in range(0, len(windows), FEAT_CHUNK):
            yield ph.complex_features(
                windows[s:s + FEAT_CHUNK],
                project_every_step=project,
            ).astype(np.float32)
    return gen


def old_featurizer(old_core, windows: np.ndarray):
    def gen():
        for s in range(0, len(windows), FEAT_CHUNK):
            yield old_core.batch_combined_features(
                windows[s:s + FEAT_CHUNK]).astype(np.float32)
    return gen


def evaluate(name: str, gen_ro, gen_te, y_ro: np.ndarray,
             y_te: np.ndarray, d_te: np.ndarray, X_te_raw: np.ndarray,
             meta_proxy: np.ndarray) -> Tuple[Dict[str, object], np.ndarray]:
    import torch

    t0 = time.time()
    K, dim = dual_gram(gen_ro, len(y_ro))
    alpha, table = choose_alpha(K, y_ro)
    w, y_mean = dual_weights(K, y_ro, alpha, gen_ro)
    del K
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    pred = predict_stream(w, y_mean, gen_te)
    del w
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    scores = summarize(d_te, pred, y_te, X_te_raw, meta_proxy)
    scores["alpha"] = alpha
    scores["alpha_curve"] = table
    scores["feature_dim"] = int(dim)
    scores["seconds"] = round(time.time() - t0, 1)
    print(f"  {name:<36} era-mean {scores['corr']['mean']:+.4f} "
          f"sharpe {scores['corr']['sharpe']:+.2f} "
          f"FNC {scores['fnc']['mean']:+.4f} "
          f"CWMM* {scores['cwmm_proxy']['mean']:+.4f} "
          f"({scores['seconds']:.0f}s, dim {dim})", flush=True)
    return scores, pred


# ---------------------------------------------------------------------------
# Row selection
# ---------------------------------------------------------------------------

def select_by_era(dates: np.ndarray, n_rows: int, per_era_cap: int,
                  seed: int) -> np.ndarray:
    """Evenly spread `n_rows` over the eras, capped per era."""
    if n_rows >= len(dates):
        return np.arange(len(dates))
    eras = np.unique(dates)
    n_eras = max(1, min(len(eras), n_rows // max(1, per_era_cap)))
    chosen = eras[np.linspace(0, len(eras) - 1,
                             n_eras).astype(np.int64)]
    g = np.random.default_rng(seed)
    out: List[int] = []
    for e in chosen:
        idx = np.flatnonzero(dates == e)
        if len(idx) > per_era_cap:
            idx = g.choice(idx, size=per_era_cap, replace=False)
        out.extend(idx.tolist())
    return np.asarray(sorted(out))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

SEED_POOL = (42, 142, 242, 342, 442)


def run(quick: bool = False, run_old: bool = True,
        project: bool = True, no_project: bool = False,
        slow: bool = False, seeds: int = 1,
        project_on: bool = False,
        test_cap: int = TEST_ROWS_PER_ERA,
        tickers: int = N_TICKERS,
        neutral_target: bool = False,
        shuffle_target: bool = False,
        shuffle_seed: int = 123,
        readout_rows: int = ROWS_READOUT,
        gbdt: bool = False,
        tag: str = "",
        target: str = TARGET_COL) -> Dict[str, object]:
    import torch

    t0 = time.time()
    root = DATA_ROOT
    print(f"data root: {root}", flush=True)
    if not root.exists():
        raise FileNotFoundError(root)

    features = feature_list(root)
    print(f"feature set: {len(features)} (small)", flush=True)

    n_tickers = 48 if quick else int(tickers)
    n_test_eras = 4 if quick else N_TEST_ERAS
    test_rpe = 8 if quick else int(test_cap)
    rows_ro = 320 if quick else int(readout_rows)

    tickers = select_tickers(root, n_tickers)
    print("loading ticker slice ...", flush=True)
    frames = {}
    for fn in (TRAIN_FILE, GA_FILE, TEST_FILE):
        X, y, d, t = load_slice(root, fn, features, tickers, target=target)
        frames[fn] = (X, y, d, t)
        print(f"  {fn}: {X.shape[0]} rows, {len(np.unique(d))} eras",
              flush=True)

    X_tr, y_tr, d_tr, t_tr = frames[TRAIN_FILE]
    X_ga, y_ga, d_ga, t_ga = frames[GA_FILE]
    X_te, y_te, d_te, t_te = frames[TEST_FILE]

    # ---- temporal split --------------------------------------------------
    ro_src = d_ga <= GA_FIT_END
    if d_tr.max() >= d_ga[ro_src].min():
        raise RuntimeError("temporal split violated: train overlaps readout")
    if d_ga[ro_src].max() >= d_te.min():
        raise RuntimeError("temporal split violated: readout overlaps test")
    print("temporal split ok: train < readout <= 2022-12-31 < test", flush=True)

    # ---- readout rows ----------------------------------------------------
    X_ro_all = np.concatenate([X_tr, X_ga[ro_src]], axis=0)
    y_ro_all = np.concatenate([y_tr, y_ga[ro_src]], axis=0)
    d_ro_all = np.concatenate([d_tr, d_ga[ro_src]], axis=0)
    t_ro_all = np.concatenate([t_tr, t_ga[ro_src]], axis=0)
    ro_idx = select_by_era(d_ro_all, rows_ro, max(2, rows_ro // 120), 0)
    ro_idx = ro_idx[np.argsort(d_ro_all[ro_idx], kind="stable")]

    # ---- test rows: 60 eras, capped rows/era ------------------------------
    g = np.random.default_rng(2)
    test_eras = np.unique(d_te)
    if len(test_eras) > n_test_eras:
        test_eras = test_eras[np.linspace(0, len(test_eras) - 1,
                                          n_test_eras).astype(np.int64)]
    te_idx: List[int] = []
    for e in test_eras:
        idx = np.flatnonzero(d_te == e)
        if len(idx) > test_rpe:
            idx = g.choice(idx, size=test_rpe, replace=False)
        te_idx.extend(idx.tolist())
    te_idx = np.asarray(sorted(te_idx))
    if len(te_idx) < len(test_eras) * 3:
        raise RuntimeError("not enough test rows for per-era metrics")

    print(f"rows: readout {len(ro_idx)} | test {len(te_idx)} "
          f"across {len(test_eras)} eras", flush=True)

    X_te_sel = X_te[te_idx]
    y_te_sel = y_te[te_idx]
    d_te_sel = d_te[te_idx]
    X_ro_sel = X_ro_all[ro_idx]
    y_ro_sel = y_ro_all[ro_idx]

    # ---- temporal windows ------------------------------------------------
    print("building per-ticker temporal windows ...", flush=True)
    win_ro_all = ticker_windows(d_ro_all, t_ro_all, TIMESTEPS)
    win_te_all = ticker_windows(d_te, t_te, TIMESTEPS)
    W_ro = X_ro_all[win_ro_all[ro_idx]]
    W_te = X_te[win_te_all[te_idx]]
    print(f"  windows: readout {W_ro.shape} | test {W_te.shape}", flush=True)

    # ---- meta-model proxy: ridge on raw features -------------------------
    print("meta-model proxy: ridge on raw features ...", flush=True)
    mu = X_ro_sel.mean(0)
    sd = X_ro_sel.std(0)
    sd[sd < 1e-6] = 1.0
    Z_ro = (X_ro_sel - mu) / sd
    Z_te = (X_te_sel - mu) / sd
    K = Z_ro @ Z_ro.T
    K[np.diag_indices_from(K)] += 100.0
    meta_pred = (Z_te @ (Z_ro.T @ np.linalg.solve(
        K, y_ro_sel - y_ro_sel.mean()))
        + y_ro_sel.mean())
    del K, Z_ro
    gc.collect()

    # Same readout rows, same test rows, no reservoir: does CP^28 add anything?
    base_scores = summarize(d_te_sel, meta_pred, y_te_sel, X_te_sel, None)
    base_scores["note"] = ("ridge on the 100 raw features, identical readout "
                          "and test rows")
    print(f"  {'ridge on raw features (no reservoir)':<36} "
          f"era-mean {base_scores['corr']['mean']:+.4f} "
          f"sharpe {base_scores['corr']['sharpe']:+.2f} "
          f"FNC {base_scores['fnc']['mean']:+.4f}", flush=True)

    results: Dict[str, object] = {
        "raw_ridge_baseline": base_scores,
        "gbdt_baseline": None,
        "model": "phantom-ghost-lattice-qnn",
        "build": "cp28-complex + multi-scale memory",
        "target": target,
        "features": len(features),
        "tickers": len(tickers),
        "temporal_window": TIMESTEPS,
        "rows": {"readout": int(len(ro_idx)), "test": int(len(te_idx)),
                 "test_eras": int(len(test_eras))},
        "device": _device(),
        "quick": bool(quick),
        "note": "CWMM* uses a ridge meta-model proxy; Numerai's real meta "
                "model is not in the snapshot.",
    }
    print(f"device: {results['device']}", flush=True)

    # ---- optional: fit the readout on feature-neutralised targets --------
    # y_perp = y - X_raw @ beta, per era.  Ridge then only sees the residual
    # the 100 raw features cannot explain, which is the quantity FNC scores.
    y_ro_fit = y_ro_sel.copy()
    if neutral_target:
        y_ro_fit = np.empty_like(y_ro_sel)
        for e in np.unique(d_ro_all[ro_idx]):
            m = d_ro_all[ro_idx] == e
            y_ro_fit[m] = neutralize(y_ro_sel[m], X_ro_sel[m])
        results["readout_target"] = "feature-neutralised"
        print("readout target: feature-neutralised per era", flush=True)

    if shuffle_target:
        rng = np.random.default_rng(int(shuffle_seed))
        for e in np.unique(d_ro_all[ro_idx]):
            m = np.flatnonzero(d_ro_all[ro_idx] == e)
            y_ro_fit[m] = y_ro_fit[m][rng.permutation(m.size)]
        results["readout_target"] = str(
            results.get("readout_target", "raw")) + "+shuffled"
        print("readout target: shuffled within era (null control)", flush=True)

    if gbdt:
        try:
            import xgboost as xgb

            t_g = time.time()
            model = xgb.XGBRegressor(
                n_estimators=400, max_depth=4, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.5, n_jobs=4,
                tree_method="hist", reg_lambda=1.0,
            )
            model.fit(X_ro_sel, y_ro_fit)
            gpred = model.predict(X_te_sel)
            gs = summarize(d_te_sel, gpred, y_te_sel, X_te_sel, None)
            gs["note"] = ("XGBoost on the 100 raw features, identical "
                          "readout and test rows")
            results["gbdt_baseline"] = gs
            print(f"  {'xgboost on raw features':<36} "
                  f"era-mean {gs['corr']['mean']:+.4f} "
                  f"sharpe {gs['corr']['sharpe']:+.2f} "
                  f"FNC {gs['fnc']['mean']:+.4f} "
                  f"({time.time() - t_g:.0f}s)", flush=True)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            results["gbdt_baseline"] = {"error": repr(exc)}

    # ---- Phantom: tau-bank / seed ensemble, or the legacy ON vs OFF ------
    seed_list = SEED_POOL[:max(1, int(seeds))]
    cross_scale = bool(slow or len(seed_list) > 1)
    on = off = None
    pred_on = pred_off = None

    if cross_scale:
        if slow:
            drift = _check_carry(ph.TAUS)
            print(f"slow carry vs core: max drift {drift:.2e}", flush=True)
            if drift > 1e-6:
                raise RuntimeError(
                    f"SlowCarry diverges from causal_slow_state_panel ({drift:.2e})")
        ro_src = (d_ro_all, X_ro_all, win_ro_all, t_ro_all, ro_idx,
                  _sel_slices(d_ro_all[ro_idx]))
        te_src = (d_te, X_te, win_te_all, t_te, te_idx,
                  _sel_slices(d_te[te_idx]))
        name = ("phantom CP^28 + tau-bank" if slow else "phantom CP^28")
        print(f"{name}: slow={slow} seeds={seed_list} "
              f"projection={'ON' if project_on else 'OFF'}", flush=True)
        cs, pred_cs, per_seed = evaluate_seeded(
            name, seed_list, ro_src, te_src, y_ro_fit, y_te_sel, d_te_sel,
            X_te_sel, meta_pred, slow=slow, project=project_on,
        )
        results["phantom_cross_scale"] = cs
        results["phantom_cross_scale_per_seed"] = per_seed
        results["slow_taus"] = [float(t) for t in ph.TAUS] if slow else []
        results["projection"] = "ON" if project_on else "OFF"
        gc.collect()

    if project and not no_project and not cross_scale:
        print("phantom CP^28 projection ON ...", flush=True)
        on, pred_on = evaluate(
            "phantom CP^28 projection ON",
            phantom_featurizer(W_ro, True),
            phantom_featurizer(W_te, True),
            y_ro_fit, y_te_sel, d_te_sel, X_te_sel, meta_pred,
        )
        results["phantom_projection_on"] = on
        gc.collect()

    if not cross_scale:
        print("phantom CP^28 projection OFF ...", flush=True)
        off, pred_off = evaluate(
            "phantom CP^28 projection OFF",
            phantom_featurizer(W_ro, False),
            phantom_featurizer(W_te, False),
            y_ro_fit, y_te_sel, d_te_sel, X_te_sel, meta_pred,
        )
        results["phantom_projection_off"] = off
        gc.collect()

    if on is not None and off is not None:
        lift = on["corr"]["mean"] - off["corr"]["mean"]
        se = float(np.sqrt(on["corr"]["se"] ** 2 + off["corr"]["se"] ** 2))
        results["projection_comparison"] = {
            "on_era_mean": on["corr"]["mean"],
            "off_era_mean": off["corr"]["mean"],
            "lift": float(lift),
            "lift_se": se,
            "winner": "projection ON" if lift >= 0 else "projection OFF",
            "per_era_spearman_of_predictions": round(
                float(spearman(pred_on, pred_off)), 4),
        }

    # ---- Old network baseline --------------------------------------------
    if run_old and OLD_CORE_PATH.exists():
        try:
            old = _load_old_core()
            print("old network: tanh reservoir + Volterra forge ...", flush=True)
            old_s, _ = evaluate(
                "old Ghost-Lattice (tanh forge)",
                old_featurizer(old, W_ro),
                old_featurizer(old, W_te),
                y_ro_fit, y_te_sel, d_te_sel, X_te_sel, meta_pred,
            )
            results["old_network"] = old_s
            if on is not None:
                results["phantom_on_vs_old"] = {
                    "phantom_on": on["corr"]["mean"],
                    "old": old_s["corr"]["mean"],
                    "lift": float(on["corr"]["mean"]
                                  - old_s["corr"]["mean"]),
                }
        except Exception as exc:  # keep the Phantom numbers if this fails
            import traceback
            traceback.print_exc()
            results["old_network"] = {"error": repr(exc)}
    elif run_old:
        results["old_network"] = {"error": f"missing {OLD_CORE_PATH}"}

    # ---- report ----------------------------------------------------------
    print("", flush=True)
    print("=" * 78, flush=True)
    print(f"NUMERAI v6 - {target} - {len(test_eras)} test eras, "
          f"{len(te_idx)} test rows", flush=True)
    print("=" * 78, flush=True)
    print(f"{'model':<38}{'era mean':>10}{'sharpe':>9}{'FNC':>9}"
          f"{'CWMM*':>9}", flush=True)
    for key, label in [
        ("phantom_cross_scale", "phantom CP^28"
         + (" + tau-bank" if slow else "") + f" x{len(seed_list)} seeds"),
        ("phantom_projection_on", "phantom CP^28 projection ON"),
        ("phantom_projection_off", "phantom CP^28 projection OFF"),
        ("raw_ridge_baseline", "ridge on raw features (no reservoir)"),
        ("gbdt_baseline", "xgboost on raw features (no reservoir)"),
        ("old_network", "old Ghost-Lattice (tanh forge)"),
    ]:
        s = results.get(key)
        if not isinstance(s, dict) or "corr" not in s:
            continue
        print(f"{label:<38}{s['corr']['mean']:>+10.4f}"
              f"{s['corr']['sharpe']:>+9.2f}"
              f"{s['fnc']['mean']:>+9.4f}"
              f"{s['cwmm_proxy']['mean']:>+9.4f}", flush=True)
    print("=" * 78, flush=True)
    print("* CWMM is measured against a ridge meta-model proxy, not Numerai's "
          "proprietary meta model.", flush=True)
    if "projection_comparison" in results:
        print(f"projection ON - OFF: {lift:+.4f} era-mean (SE {se:.4f}) -> "
              f"{results['projection_comparison']['winner']}", flush=True)
    if "phantom_on_vs_old" in results:
        d = results["phantom_on_vs_old"]
        print(f"phantom ON - old: {d['lift']:+.4f} era-mean", flush=True)
    print(f"runtime {time.time() - t0:.0f}s", flush=True)

    if tag:
        out = HERE / f"numerai_v6_phantom_{tag}.json"
    elif quick:
        out = HERE / "numerai_v6_phantom_quick.json"
    elif cross_scale and test_rpe != TEST_ROWS_PER_ERA:
        out = HERE / "numerai_v6_phantom_multiscale_wide.json"
    elif cross_scale:
        out = HERE / "numerai_v6_phantom_multiscale.json"
    elif test_rpe != TEST_ROWS_PER_ERA:
        out = HERE / "numerai_v6_phantom_eval_wide.json"
    else:
        out = HERE / "numerai_v6_phantom_eval.json"
    out.write_text(json.dumps(results, indent=2, default=str),
                   encoding="utf-8")
    print(f"\nwrote {out}", flush=True)
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="Phantom Ghost-Lattice Numerai v6 eval")
    ap.add_argument("--quick", action="store_true", help="smoke test")
    ap.add_argument("--no-old", action="store_true",
                    help="skip the old-network baseline")
    ap.add_argument("--no-project", action="store_true",
                    help="run projection OFF only (skip projection ON)")
    ap.add_argument("--slow", action="store_true",
                    help="add the tau = 2/8/26 causal slow-state bank")
    ap.add_argument("--seeds", type=int, default=1,
                    help="number of reservoir seeds to rank-average (1-5)")
    ap.add_argument("--project", action="store_true",
                    help="use projection ON for the tau-bank/seed path "
                         "(default OFF, the 60-era winner)")
    ap.add_argument("--tickers", type=int, default=N_TICKERS,
                    help="size of the ticker oven (default 320; the full "
                         "snapshot holds ~5,000)")
    ap.add_argument("--shuffle-target", action="store_true",
                    help="permute readout targets within era (null control)")
    ap.add_argument("--gbdt", action="store_true",
                    help="also fit an XGBoost baseline on the raw features")
    ap.add_argument("--readout-rows", type=int, default=ROWS_READOUT,
                    help="rows used to fit the readout (default 2400; the "
                         "ridge sees 10,092 features, so this is the "
                         "data-starvation knob)")
    ap.add_argument("--shuffle-seed", type=int, default=123,
                    help="seed for --shuffle-target (default 123)")
    ap.add_argument("--tag", default="",
                    help="name the output JSON numerai_v6_phantom_<tag>.json")
    ap.add_argument("--target", default=TARGET_COL,
                    help="score target column (default: target_jupiter_60)")
    ap.add_argument("--neutral-target", action="store_true",
                    help="fit the readout on feature-neutralised targets "
                         "(the quantity FNC scores)")
    ap.add_argument("--test-cap", type=int, default=TEST_ROWS_PER_ERA,
                    help="max test rows per era (default 40; the oven holds "
                         "up to 320, and per-era Spearman noise scales as "
                         "1/sqrt(n-1))")
    args = ap.parse_args()
    try:
        run(quick=args.quick, run_old=not args.no_old,
            no_project=args.no_project, slow=args.slow,
            seeds=args.seeds, project_on=args.project,
            test_cap=args.test_cap, tickers=args.tickers,
            neutral_target=args.neutral_target,
            shuffle_target=args.shuffle_target,
            shuffle_seed=args.shuffle_seed,
            readout_rows=args.readout_rows, gbdt=args.gbdt, tag=args.tag,
            target=args.target)
    except Exception:
        import traceback
        traceback.print_exc()
        raise SystemExit(1)
    finally:
        gc.collect()
