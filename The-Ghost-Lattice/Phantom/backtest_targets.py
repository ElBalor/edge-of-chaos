#!/usr/bin/env python3
"""Hold out once, score the Ghost-Lattice against every v6.0 target.

The single-target holdout in ``code/numerai_retrain_results.json`` answers
"does this readout work on target_jupiter_60".  Numerai ships a family of
60-day targets, and a readout that carries signal should not depend on which
supervised label it was asked to predict.

This script fixes one split, builds the forge once, then fits the same
closed-form ridge against each target separately.  The result is a
distribution over targets (and over eras inside each target), so the holdout
is a spread rather than a single window.

Protocol, identical for every target:

  * rows      : ``--rows-per-era`` tickers per era, fixed RNG seed
  * split     : fit on eras <= ``--cutoff``, score every later era
  * alpha     : chosen on the last ``--val-eras`` fit eras, grid from
                ``--alphas`` (the holdout is never used to pick it)
  * metric    : per-era Spearman of the prediction against that target

Usage:
    python backtest_targets.py
    python backtest_targets.py --start 2022-01-01 --cutoff 2025-06-30 --rows-per-era 24
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CODE_DIR = HERE.parent / "code"
sys.path.insert(0, str(CODE_DIR))

from ghost_lattice_live import LiveModel          # noqa: E402
from live_adaptive import era_normalise           # noqa: E402
from run_numerai_v6_eval import FEAT_CHUNK, _spearman, forge_chunk  # noqa: E402

ROOT_REL = Path("data") / "Numerai" / "v6.0"
MULTI = "validation_current_multi.parquet"
OUT = HERE / "numerai_v6_multitarget_holdout.json"


def era_zscores(values: np.ndarray) -> np.ndarray:
    mu, sd = values.mean(), values.std()
    return (values - mu) / sd if sd > 1e-9 else np.zeros_like(values)


def solve(phi, y, alpha: float):
    """Dual-form ridge: beta = phi' (phi phi' + alpha I)^-1 (y - mean)."""
    mean = float(np.mean(y))
    k = phi @ phi.T
    k.diagonal().add_(alpha)
    dual = np.linalg.solve(k, y - mean)
    return dual, mean


def main() -> int:
    ap = argparse.ArgumentParser(description="multi-target holdout for the Ghost-Lattice")
    ap.add_argument("--start", default="2022-01-01")
    ap.add_argument("--cutoff", default="2025-06-30",
                    help="last era used to fit the readout")
    ap.add_argument("--rows-per-era", type=int, default=24)
    ap.add_argument("--val-eras", type=int, default=12,
                    help="fit eras held back to choose alpha")
    ap.add_argument("--alphas", default="0.1,1,10,100,1000,10000")
    ap.add_argument("--state", type=Path, default=CODE_DIR / "live_state_recent")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--blend", action="store_true",
                    help="also fit a raw-feature ridge and score z-scored blends")
    ap.add_argument("--blend-weights", default="0,0.25,0.5,0.75,1",
                    help="forge weight in the blend (0 = raw ridge, 1 = forge)")
    args = ap.parse_args()

    t0 = time.time()
    model = LiveModel.load(args.state, device="cpu")
    root = HERE.parents[1] / ROOT_REL

    import pyarrow.parquet as pq

    pf = pq.ParquetFile(root / MULTI)
    names = set(pf.schema_arrow.names)
    targets = [c for c in sorted(names) if c.startswith("target")]
    if not targets:
        raise SystemExit(f"{MULTI} has no target columns")

    cols = list(model.features) + targets + ["date"]
    tbl = pf.read(columns=cols)
    dates_all = pd.to_datetime(tbl.column("date").to_pandas()).values.astype("datetime64[D]")
    X_all = np.column_stack([tbl.column(c).to_numpy(zero_copy_only=False)
                             for c in model.features]).astype(np.float32)
    Y_all = np.column_stack([tbl.column(c).to_numpy(zero_copy_only=False)
                             for c in targets]).astype(np.float32)
    del tbl
    gc.collect()

    start = np.datetime64(args.start, "D")
    usable = (dates_all >= start) & np.isfinite(Y_all).any(axis=1)
    rng = np.random.default_rng(args.seed)
    keep: list[int] = []
    for era in np.unique(dates_all[usable]):
        idx = np.flatnonzero(usable & (dates_all == era))
        if idx.size > args.rows_per_era:
            idx = rng.choice(idx, size=args.rows_per_era, replace=False)
        keep.extend(sorted(idx.tolist()))
    keep_a = np.asarray(keep, dtype=np.int64)
    X, Y, dates = X_all[keep_a], Y_all[keep_a], dates_all[keep_a]
    del X_all, Y_all
    gc.collect()
    print(f"{len(dates)} rows · {len(np.unique(dates))} eras · "
          f"{len(targets)} targets · {len(model.features)} features", flush=True)

    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    X = era_normalise(X, dates)
    X = ((X - model.mu) / model.sd).astype(np.float32)

    phi = np.concatenate([
        forge_chunk(chunk, model.tau_net, model.reservoirs)
        for chunk in (X[i:i + FEAT_CHUNK] for i in range(0, len(X), FEAT_CHUNK))
    ], axis=0).astype(np.float32)
    gc.collect()
    print(f"forge ready: {phi.shape[1]} features in {time.time() - t0:.0f}s", flush=True)

    cutoff = np.datetime64(args.cutoff, "D")
    fit_mask = dates <= cutoff
    test_mask = ~fit_mask
    if test_mask.sum() < 1 or fit_mask.sum() < 1:
        raise SystemExit("split produced an empty side; check --start/--cutoff")

    eras_fit = np.unique(dates[fit_mask])
    if len(eras_fit) <= args.val_eras + 5:
        raise SystemExit("not enough fit eras for the alpha window")
    inner_eras = eras_fit[:-args.val_eras]
    val_eras = eras_fit[-args.val_eras:]

    grid = [float(a) for a in args.alphas.split(",")]
    fit_idx = np.flatnonzero(fit_mask)
    inner_idx = fit_idx[np.isin(dates[fit_idx], inner_eras)]
    val_idx = fit_idx[np.isin(dates[fit_idx], val_eras)]
    test_idx = np.flatnonzero(test_mask)
    test_eras = np.unique(dates[test_idx])

    phi_fit = phi[fit_idx]
    k_inner = phi[inner_idx] @ phi[inner_idx].T
    c_val = phi[val_idx] @ phi[inner_idx].T
    c_test = phi[test_idx] @ phi_fit.T
    phi_hold = phi[val_idx]

    results = {}
    per_target_series = {}
    for j, target in enumerate(targets):
        y_all_t = Y[:, j]
        if not np.isfinite(y_all_t[fit_idx]).any():
            continue
        y_fit = y_all_t[fit_idx]
        y_val = y_all_t[val_idx]
        y_test = y_all_t[test_idx]
        finite = np.isfinite(y_test)
        if finite.sum() < 0.5 * len(y_test) or not np.isfinite(y_fit).all():
            # A target with gaps does not support this split; record and skip.
            results[target] = {"skipped": "non-finite target rows"}
            continue

        y_inner = y_all_t[inner_idx]
        best_alpha, best_score = grid[0], -np.inf
        for alpha in grid:
            mean_in = float(np.mean(y_inner))
            k = k_inner.copy()
            k += alpha * np.eye(len(k), dtype=k.dtype)
            dual = np.linalg.solve(k, y_inner - mean_in)
            pred = c_val @ dual + mean_in
            scores = [_spearman(pred[dates[val_idx] == era][:],
                                y_val[dates[val_idx] == era])
                      for era in val_eras]
            scores = [s for s in scores if np.isfinite(s)]
            score = float(np.mean(scores)) if scores else -np.inf
            if score > best_score:
                best_alpha, best_score = alpha, score

        mean_fit = float(np.mean(y_fit))
        k = phi_fit @ phi_fit.T
        k += best_alpha * np.eye(len(k), dtype=k.dtype)
        dual = np.linalg.solve(k, y_fit - mean_fit)
        pred_test = c_test @ dual + mean_fit

        # Same rows, same alpha, no reservoir: the linear baseline the blend
        # is measured against.
        x_fit, x_test = X[fit_idx], X[test_idx]
        gram = x_fit.T @ x_fit
        gram = gram + best_alpha * np.eye(gram.shape[0], dtype=gram.dtype)
        beta_raw = np.linalg.solve(gram, x_fit.T @ (y_fit - mean_fit))
        pred_raw = x_test @ beta_raw + mean_fit

        blends = {}
        if args.blend:
            z_forge = np.zeros(len(test_idx))
            z_raw = np.zeros(len(test_idx))
            for era in test_eras:
                m = dates[test_idx] == era
                if m.sum() < 5:
                    continue
                z_forge[m] = era_zscores(pred_test[m])
                z_raw[m] = era_zscores(pred_raw[m])
            for w in [float(x) for x in args.blend_weights.split(",")]:
                mixed = w * z_forge + (1.0 - w) * z_raw
                vals = []
                for era in test_eras:
                    m = dates[test_idx] == era
                    if m.sum() < 5:
                        continue
                    rho = _spearman(mixed[m], y_test[m])
                    if np.isfinite(rho):
                        vals.append(float(rho))
                if len(vals) < 5:
                    continue
                a = np.asarray(vals)
                blends[f"{w:g}"] = {
                    "forge_weight": w,
                    "mean": float(a.mean()),
                    "std": float(a.std(ddof=1)),
                    "sharpe": float(a.mean() / a.std(ddof=1)),
                    "hit": float((a > 0).mean()),
                }

        series = []
        for era in test_eras:
            m = dates[test_idx] == era
            if m.sum() < 5:
                continue
            rho = _spearman(pred_test[m], y_test[m])
            if np.isfinite(rho):
                series.append({"era": str(era), "corr": float(rho)})
        if len(series) < 5:
            results[target] = {"skipped": "too few scorable eras"}
            continue

        v = np.asarray([s["corr"] for s in series])
        results[target] = {
            "alpha": best_alpha,
            "inner_val_spearman": best_score,
            "eras": len(v),
            "mean": float(v.mean()),
            "std": float(v.std(ddof=1)),
            "sharpe": float(v.mean() / v.std(ddof=1)),
            "hit": float((v > 0).mean()),
            "t": float(v.mean() / (v.std(ddof=1) / np.sqrt(len(v)))),
            "window": [series[0]["era"], series[-1]["era"]],
            "blend": blends or None,
        }
        per_target_series[target] = series
        print(f"  {target:<28} alpha {best_alpha:>7g}  mean {v.mean():+.4f}  "
              f"sharpe {v.mean() / v.std(ddof=1):+.2f}  eras {len(v)}", flush=True)

    scored = {k: v for k, v in results.items() if "mean" in v}
    if not scored:
        raise SystemExit("no target produced a scorable holdout")

    means = np.asarray([v["mean"] for v in scored.values()])
    sharpes = np.asarray([v["sharpe"] for v in scored.values()])

    blend_summary = {}
    if args.blend:
        for w in [float(x) for x in args.blend_weights.split(",")]:
            key = f"{w:g}"
            vals, shs = [], []
            for v in scored.values():
                entry = (v.get("blend") or {}).get(key)
                if entry:
                    vals.append(entry["mean"])
                    shs.append(entry["sharpe"])
            if vals:
                blend_summary[key] = {
                    "targets": len(vals),
                    "mean_of_means": float(np.mean(vals)),
                    "mean_sharpe": float(np.mean(shs)),
                    "positive_targets": int(np.sum(np.asarray(vals) > 0)),
                }
    payload = {
        "model": "phantom-ghost-lattice-qnn",
        "protocol": {
            "source": MULTI,
            "start": args.start,
            "cutoff": args.cutoff,
            "rows_per_era": args.rows_per_era,
            "val_eras": args.val_eras,
            "alphas": grid,
            "rows": int(len(dates)),
            "forge_features": int(phi.shape[1]),
            "test_eras": int(len(test_eras)),
        },
        "per_target": results,
        "series": per_target_series,
        "blend": blend_summary or None,
        "distribution": {
            "targets": len(scored),
            "mean_of_means": float(means.mean()),
            "median_of_means": float(np.median(means)),
            "std_of_means": float(means.std(ddof=1)),
            "positive_targets": int((means > 0).sum()),
            "mean_sharpe": float(sharpes.mean()),
            "best": max(scored, key=lambda k: scored[k]["mean"]),
            "worst": min(scored, key=lambda k: scored[k]["mean"]),
        },
        "built_utc": pd.Timestamp.utcnow().isoformat(),
        "seconds": round(time.time() - t0, 1),
    }
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\ndistribution:", json.dumps(payload["distribution"], indent=2), flush=True)
    print(f"wrote {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
