#!/usr/bin/env python3
"""Rebuild the round-1409 Phantom submission (``phantom_round1409.csv``).

Round 1409 was submitted from a script that was never committed, so this file
reconstructs the pipeline it must have run.  The numbers below were recovered
from the surviving artifacts, not guessed:

  * ``live_state/phantom_model.npz`` holds ``w`` of length 10092, which is
    exactly ``complex_features`` on a 5-step, 100-feature window with the
    package defaults (3 reservoirs x 5 taps x 841 gauge-invariant observables).
  * ``submissions/phantom_round1409_meta.json`` records alpha 1000, 100
    features, readout span 2026-05-01..2026-11-20, and 7055 live rows.
  * ``npz['y_mean']`` = 0.5169117450714111 is the float32 mean of the 680
    readout rows selected by ``select_by_era(dates, 1020, 40, seed=28)`` over
    the eras in that span that actually carry a target (17 of the 30 requested
    eras have ``target_jupiter_60``).  That reproduces the training sample
    bit-for-bit, which is how the row selection was recovered.

What is *not* bit-reproducible is the weight vector itself.  680 rows against
10092 features at alpha 1000 is a sample-dominated fit: any difference in the
feature panel produces an essentially orthogonal ``w``.  So this script has two
paths:

  --model live_state/phantom_model.npz   replay the archived weights (default).
                                         Reproduces the submitted CSV.
  --refit                                retrain from the validation snapshot
                                         using the recovered recipe.

``--verify`` scores either path against the archived CSV.

Usage
-----
    python generate_round1409.py --verify                # replay + compare
    python generate_round1409.py --refit --verify        # retrain + compare
    python generate_round1409.py --out /tmp/r1409.csv     # write anywhere

The default output is ``phantom_round1409_rebuilt.csv`` so a reproduction run
never overwrites the file that was actually submitted.

Exit codes: 0 ok, 1 failure, 3 produced a file but verification failed.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import ghost_lattice as gl  # noqa: E402
from run_phantom_numerai_eval import ticker_windows, select_by_era  # noqa: E402

# ---------------------------------------------------------------------------
# Recovered round-1409 configuration
# ---------------------------------------------------------------------------

ROUND = 1409
LIVE_ERA = "2026-11-25"
WINDOW = 5                      # npz w encodes 5-step windows
ALPHA = 1000.0                  # meta.json and npz
READOUT_SPAN = ("2026-05-01", "2026-11-20")
READOUT_ROWS = 1020             # requested; 680 land after per-era capping
READOUT_CAP = 40                # select_by_era per-era cap
READOUT_SEED = 28               # recovered from the npz target mean
FEAT_CHUNK = 256                # chunk size used when streaming features
TARGET_COL = "target_jupiter_60"

MODEL_NPZ = HERE / "live_state" / "phantom_model.npz"
ARCHIVED_CSV = HERE / "submissions" / f"phantom_round{ROUND}.csv"
# never overwrite the submitted artifact by default
DEFAULT_OUT = HERE / "submissions" / f"phantom_round{ROUND}_rebuilt.csv"
DEFAULT_META = HERE / "submissions" / f"phantom_round{ROUND}_rebuilt_meta.json"

LIVE_FILE = f"live_{LIVE_ERA.replace('-', '')}.parquet"
HISTORY_FILE = "validation_current_small.parquet"


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

def data_root(explicit: Optional[str] = None) -> Path:
    """Locate the Numerai v6.0 snapshot directory.

    ``The-Ghost-Lattice/Phantom`` -> ``Edge-Of-Chaos/data/Numerai/v6.0``.
    Override with ``--data-root`` or ``GL_DATA_ROOT``.
    """
    import os

    if explicit:
        root = Path(explicit)
    elif os.environ.get("GL_DATA_ROOT"):
        root = Path(os.environ["GL_DATA_ROOT"])
    else:
        root = HERE.parents[1] / "data" / "Numerai" / "v6.0"
    if not root.is_dir():
        raise SystemExit(f"snapshot directory not found: {root}")
    return root


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def feature_names(root: Path, npz: Optional[dict] = None) -> List[str]:
    """The 100 feature columns the model was trained on, in weight order."""
    if npz is not None and "features" in npz:
        return [str(f) for f in npz["features"]]
    meta = json.loads((root / "features.json").read_text(encoding="utf-8"))
    feats = [f for f in meta["feature_sets"]["small"]
             if f.startswith("feature_") and f != "feature_country"]
    if len(feats) != 100:
        raise SystemExit(f"expected 100 features, got {len(feats)}")
    return list(feats)


def load_live(path: Path, features: Sequence[str]) -> pd.DataFrame:
    """The single live era: one row per ticker, parquet order preserved."""
    import pyarrow.parquet as pq

    cols = ["numerai_ticker", "date"] + list(features)
    live = pq.ParquetFile(path).read(columns=cols).to_pandas()
    live[features] = np.nan_to_num(
        live[features].to_numpy(np.float32), nan=0.0, posinf=0.0, neginf=0.0
    )
    return live


def load_history(path: Path, features: Sequence[str], before: str) -> pd.DataFrame:
    """Everything before the live era, needed for each ticker's 5-step window."""
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    cols = ["numerai_ticker", "date", TARGET_COL] + list(features)
    parts = []
    for i in range(pf.num_row_groups):
        t = pf.read_row_group(i, columns=cols).to_pandas()
        t = t[t["date"] < before]
        if len(t):
            parts.append(t)
    hist = pd.concat(parts, ignore_index=True)
    hist[list(features)] = np.nan_to_num(
        hist[list(features)].to_numpy(np.float32), nan=0.0, posinf=0.0, neginf=0.0
    )
    return hist


def load_history_slim(path: Path, features: Sequence[str], before: str,
                      live_tickers: Sequence[str], refit: bool) -> pd.DataFrame:
    """Load only the history rows the live windows and readout can touch.

    The full validation snapshot is ~2.7M rows x 100 features.  Sorting it
    needs more memory than many laptops have free.  This keeps every row in
    the readout span (so the sample selection is unchanged), the four prior
    rows of each selected sample row, and the four prior rows of every live
    ticker.  The result is ~40k rows instead of millions, with the exact same
    windows.
    """
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    key_cols = ["numerai_ticker", "date", TARGET_COL]
    keys_list = []
    for i in range(pf.num_row_groups):
        keys_list.append(pf.read_row_group(i, columns=key_cols).to_pandas())
    keys = pd.concat(keys_list, ignore_index=True)
    del keys_list

    keep = keys["date"].to_numpy() < before
    keys = keys.loc[keep].reset_index(drop=True)
    n = len(keys)
    if n == 0:
        raise SystemExit(f"no history rows before {before}")

    tickers = keys["numerai_ticker"].to_numpy()
    dates = keys["date"].to_numpy()
    code, uniques = pd.factorize(tickers)
    order = np.lexsort((dates, code))
    order = order.astype(np.int32)
    code_sorted = code[order]
    prev = np.full(n, -1, dtype=np.int32)
    same = code_sorted[1:] == code_sorted[:-1]
    prev[1:] = np.where(same, np.arange(n - 1, dtype=np.int32), -1)
    pos_of_row = np.empty(n, dtype=np.int32)
    pos_of_row[order] = np.arange(n, dtype=np.int32)

    def add_chain(needed: set, row: int, steps: int) -> None:
        pos = int(pos_of_row[row])
        for _ in range(steps + 1):
            if pos < 0:
                break
            needed.add(int(order[pos]))
            pos = int(prev[pos])

    needed: set = set()

    # All pool rows for the readout span, so readout_sample() selects the
    # same 680 rows.
    if refit:
        lo, hi = READOUT_SPAN
        d = keys["date"].to_numpy()
        y = keys[TARGET_COL].to_numpy(np.float64)
        pool = np.flatnonzero((d >= lo) & (d <= hi) & np.isfinite(y))
        needed.update(int(i) for i in pool)
        if len(pool):
            picked = pool[select_by_era(d[pool], READOUT_ROWS,
                                        READOUT_CAP, READOUT_SEED)]
            for r in picked:
                add_chain(needed, int(r), WINDOW - 1)

    # Last history row for each live ticker, plus its predecessors.
    live_set = set(map(str, live_tickers))
    ends = np.flatnonzero(np.r_[code_sorted[1:] != code_sorted[:-1], True])
    for e in ends:
        name = str(uniques[code_sorted[e]])
        if name in live_set:
            add_chain(needed, int(order[e]), WINDOW - 1)

    needed_sorted = np.asarray(sorted(needed), dtype=np.int64)
    X = np.empty((len(needed_sorted), len(features)), dtype=np.float32)
    # Stream feature batches; copy only the needed rows.
    row_base = 0
    pos_ptr = 0
    for batch in pf.iter_batches(batch_size=65536, columns=list(features)):
        b = batch.to_pandas().to_numpy(np.float32)
        b_end = row_base + len(b)
        while pos_ptr < len(needed_sorted) and needed_sorted[pos_ptr] < b_end:
            rid = int(needed_sorted[pos_ptr])
            if rid >= row_base:
                X[pos_ptr] = np.nan_to_num(b[rid - row_base], nan=0.0,
                                           posinf=0.0, neginf=0.0)
            pos_ptr += 1
        row_base = b_end
        del b
    if pos_ptr != len(needed_sorted):
        raise SystemExit("failed to load all needed history features")

    hist = keys.iloc[needed_sorted].reset_index(drop=True).copy()
    for j, col in enumerate(features):
        hist[col] = X[:, j]
    return hist


# ---------------------------------------------------------------------------
# Windows
# ---------------------------------------------------------------------------

def stack_windows(frames: Iterable[pd.DataFrame], features: Sequence[str],
                  select: np.ndarray) -> Tuple[np.ndarray, pd.DataFrame]:
    """Causal, ticker-local windows over a concatenated frame.

    ``ticker_windows`` is the project's own rule: walk each row backwards
    through its ticker's history, repeating the row that opens the chain when
    there is not enough history.  Building the windows over history + live
    together is what makes the live row see its four previous eras.

    ``select`` holds positions in the sorted concatenated frame; only those
    rows are materialised, so the full history never becomes an (N, 5, 100)
    array.
    """
    frame = pd.concat(list(frames), ignore_index=True)
    frame = frame.sort_values(["date", "numerai_ticker"], kind="stable")
    frame = frame.reset_index(drop=True)
    dates = frame["date"].to_numpy()
    tickers = frame["numerai_ticker"].to_numpy()
    idx = ticker_windows(dates, tickers, WINDOW)[select]
    X = frame[list(features)].to_numpy(np.float32)
    return X[idx], frame


def featurize(windows: np.ndarray) -> np.ndarray:
    """Stream the CP^28 reservoir over the windows, projection OFF."""
    out = []
    for s in range(0, len(windows), FEAT_CHUNK):
        out.append(
            gl.complex_features(
                windows[s:s + FEAT_CHUNK], project_every_step=False
            ).astype(np.float32)
        )
    return np.concatenate(out, axis=0)


# ---------------------------------------------------------------------------
# Readout
# ---------------------------------------------------------------------------

def readout_sample(hist: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The 680-row training sample recovered from the npz target mean."""
    lo, hi = READOUT_SPAN
    mask = (
        (hist["date"] >= lo)
        & (hist["date"] <= hi)
        & np.isfinite(hist[TARGET_COL].to_numpy(np.float64))
    )
    pool = np.flatnonzero(mask.to_numpy())
    if not len(pool):
        raise SystemExit(f"no rows with {TARGET_COL} between {lo} and {hi}")
    dates = hist["date"].to_numpy()
    picked = pool[select_by_era(dates[pool], READOUT_ROWS, READOUT_CAP, READOUT_SEED)]
    picked = picked[np.argsort(dates[picked], kind="stable")]
    y = hist[TARGET_COL].to_numpy(np.float64)[picked]
    return hist.iloc[picked], y, dates[picked]


def fit_primal(F: np.ndarray, y: np.ndarray, alpha: float):
    """Dual-form ridge on column-standardised features.

    The 10,092 CP^28 features do not share one scale, so an unpenalised
    ridge puts most of the penalty on the small-variance features.  Scaling
    each column by its readout mean/std before the fit is what makes the
    readout stable across recent folds.
    """
    F = F.astype(np.float64)
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd < 1e-6] = 1.0
    Z = (F - mu) / sd
    y_mean = float(np.float32(y.mean()))   # npz stores float32
    K = Z @ Z.T
    K[np.diag_indices_from(K)] += alpha
    coef = np.linalg.solve(K, y - y_mean)
    return ((Z.T @ coef).astype(np.float32), y_mean,
            mu.astype(np.float32), sd.astype(np.float32))


# ---------------------------------------------------------------------------
# Submission
# ---------------------------------------------------------------------------

def rank_signal(pred: np.ndarray) -> np.ndarray:
    """Integer ranks 1..n over n, exactly as the archived file was written."""
    n = len(pred)
    order = np.argsort(pred, kind="stable")
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.arange(1, n + 1)
    return ranks / n


def write_submission(tickers: np.ndarray, signal: np.ndarray, out: Path,
                     meta_path: Path, record: Dict) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"numerai_ticker": tickers, "signal": signal}).to_csv(
        out, index=False, float_format="%.16g"
    )
    meta_path.write_text(json.dumps(record, indent=2), encoding="utf-8")


def validate(tickers: np.ndarray, signal: np.ndarray, example: Optional[pd.DataFrame]) -> Dict:
    uniq = np.unique(tickers)
    rec = {
        "rows": int(len(tickers)),
        "unique_tickers": int(len(uniq)),
        "no_duplicates": bool(len(uniq) == len(tickers)),
        "no_nan": bool(np.isfinite(signal).all()),
        "signal_min": float(signal.min()),
        "signal_max": float(signal.max()),
        "in_unit_interval": bool(((signal > 0) & (signal <= 1)).all()),
    }
    if example is not None:
        ex = set(example["numerai_ticker"])
        rec["example_tickers"] = int(len(ex))
        rec["only_in_submission"] = int(len(set(tickers) - ex))
        rec["only_in_example"] = int(len(ex - set(tickers)))
    return rec


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------

def verify(path: Path, tickers: np.ndarray, signal: np.ndarray) -> int:
    """Compare a generated file with the archived round-1409 artifact."""
    if not path.is_file():
        print(f"verify: no archive at {path} — nothing to compare")
        return 0
    old = pd.read_csv(path).set_index("numerai_ticker")["signal"]
    missing = [t for t in tickers if t not in old.index]
    if missing:
        print(f"verify: {len(missing)} generated tickers absent from the archive")
        return 3
    ref = old.loc[list(tickers)].to_numpy(np.float64)
    r_new = pd.Series(signal).rank().to_numpy()
    r_old = pd.Series(ref).rank().to_numpy()
    diff = np.abs(r_new - r_old)
    rho = float(np.corrcoef(r_new, r_old)[0, 1])
    exact = int((diff == 0).sum())
    print("\n=== verification against submissions/phantom_round1409.csv ===")
    print(f"rows            {len(signal)}")
    print(f"rank spearman   {rho:.6f}")
    print(f"identical ranks {exact}/{len(signal)} ({100.0 * exact / len(signal):.2f}%)")
    print(f"max rank diff   {diff.max():.0f}")
    print(f"rows off by >5  {int((diff > 5).sum())}")
    if exact == len(signal):
        print("result          bit-identical ranking")
        return 0
    if rho >= 0.999:
        print("result          reproduced within reordering noise (>=0.999)")
        return 0
    print("result          NOT reproduced")
    return 3


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(
        description="Build a Phantom (CP28) submission for a Numerai round"
    )
    ap.add_argument("--round", type=int, default=ROUND,
                    help="Numerai round number written into the meta (default 1409)")
    ap.add_argument("--live-era", default=LIVE_ERA,
                    help="live era date YYYY-MM-DD (default 2026-11-25); "
                         "history is cut before this date")
    ap.add_argument("--data-root", help="Numerai v6.0 snapshot directory")
    ap.add_argument("--live", help="live parquet (default live_<era>.parquet)")
    ap.add_argument("--history", help=f"history parquet (default {HISTORY_FILE})")
    ap.add_argument("--model", help=f"weights npz (default {MODEL_NPZ.name})")
    ap.add_argument("--refit", action="store_true",
                    help="retrain from history instead of replaying the archive")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--meta", default=str(DEFAULT_META))
    ap.add_argument("--verify", nargs="?", const=str(ARCHIVED_CSV), default=None,
                    help="compare the result with an archived CSV")
    args = ap.parse_args()

    round_no = args.round
    live_era = args.live_era
    live_file = f"live_{live_era.replace('-', '')}.parquet"

    t0 = time.time()
    root = data_root(args.data_root)
    live_path = Path(args.live) if args.live else root / live_file
    hist_path = Path(args.history) if args.history else root / HISTORY_FILE
    model_path = Path(args.model) if args.model else MODEL_NPZ

    npz = None
    if not args.refit:
        if not model_path.is_file():
            raise SystemExit(
                f"weights not found: {model_path}\n"
                "Pass --model or use --refit to retrain from history."
            )
        npz = dict(np.load(model_path, allow_pickle=True))

    features = feature_names(root, npz)
    live = load_live(live_path, features)
    print(f"live    {live_path.name}: {len(live)} rows, era {live['date'].iloc[0]}")
    hist = load_history_slim(hist_path, features, live_era,
                             live["numerai_ticker"].to_numpy(), args.refit)
    print(f"history {hist_path.name}: {len(hist)} rows loaded before {live_era}")

    combined = pd.concat([hist, live], ignore_index=True)
    ordered = combined.sort_values(["date", "numerai_ticker"], kind="stable")
    live_mask = ordered["date"].to_numpy() == live["date"].iloc[0]
    live_pos = np.flatnonzero(live_mask)
    if len(live_pos) != len(live):
        raise SystemExit(
            f"live row count changed while stacking ({len(live_pos)} != {len(live)})"
        )
    del combined, ordered
    live_windows, frame = stack_windows([hist, live], features, live_pos)
    live_tickers = frame["numerai_ticker"].to_numpy()[live_pos]

    if args.refit:
        sample, y, eras = readout_sample(hist)
        print(f"readout {len(sample)} rows across {len(np.unique(eras))} eras "
              f"({eras.min()}..{eras.max()})")
        # windows of the sampled rows, in sample order
        sample_idx = sample.index.to_numpy()
        train_windows, _ = stack_windows([hist], features, sample_idx)
        F_ro = featurize(train_windows)
        print(f"features readout {F_ro.shape}")
        w, y_mean, feat_mu, feat_sd = fit_primal(F_ro, y, ALPHA)
        del F_ro
        model_desc = "phantom-cp28-multiscale (refit, standardised readout)"
        params = {"refit": True, "readout_rows_requested": READOUT_ROWS,
                  "readout_rows_used": int(len(sample)),
                  "readout_cap": READOUT_CAP, "readout_seed": READOUT_SEED,
                  "feature_standardisation": True}
    else:
        w = npz["w"].astype(np.float32)
        y_mean = float(npz["y_mean"])
        feat_mu = feat_sd = None
        model_desc = "phantom-cp28-multiscale (archived weights)"
        params = {"refit": False, "model": str(model_path)}

    F_live = featurize(live_windows)
    if F_live.shape[1] != len(w):
        raise SystemExit(
            f"dimension mismatch: features {F_live.shape[1]} vs weights {len(w)}"
        )
    if feat_mu is not None:
        Z_live = (F_live.astype(np.float64) - feat_mu.astype(np.float64)) / feat_sd.astype(np.float64)
        pred = Z_live @ w.astype(np.float64) + y_mean
    else:
        pred = F_live.astype(np.float64) @ w.astype(np.float64) + y_mean
    signal = rank_signal(pred)

    # keep the live file's own order when it matches the stacked order
    out_path = Path(args.out)
    meta_path = Path(args.meta)
    example = None
    ex_path = root / "live_example_preds.csv"
    if ex_path.is_file():
        example = pd.read_csv(ex_path)
    checks = validate(live_tickers, signal, example)

    record = {
        "model": "phantom-cp28-multiscale",
        "round": round_no,
        "projection": False,
        "alpha": ALPHA,
        "features": len(features),
        "window": WINDOW,
        "readout_rows": READOUT_ROWS,
        "readout_eras": list(READOUT_SPAN),
        "live_era": str(live["date"].iloc[0]),
        "live_rows": int(len(signal)),
        "checks": checks,
        "reconstructed": True,
        "model_path": model_desc,
        "params": params,
        "written_utc": datetime.now(timezone.utc).isoformat(),
        "seconds": round(time.time() - t0, 1),
    }
    write_submission(live_tickers, signal, out_path, meta_path, record)

    print(f"wrote   {out_path}  ({len(signal)} rows, {record['seconds']}s)")
    print(f"meta    {meta_path}")
    if not (checks["no_nan"] and checks["in_unit_interval"]
            and checks["no_duplicates"]):
        print("checks FAILED", checks)
        return 1
    print("checks  ok: no NaN, in (0,1], unique tickers")

    if args.verify:
        return verify(Path(args.verify), live_tickers, signal)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
