#!/usr/bin/env python3
"""Write a Numerai submission from the *live* snapshot.

This is a standalone writer.  `live_submit.py` is deliberately left untouched
(project guardrail), but its output path was not submittable:

  * it reads ``validation_2024-2026_small.parquet`` (last era 2026-01-09), not
    the live snapshot, so the ticker universe is months out of date;
  * it writes the header ``ticker,prediction`` with integer row indices as the
    ticker, which Numerai rejects on upload;
  * its ``--push`` branch only prints a reminder and never calls the API;
  * it standardises with statistics from every pooled row but fits the weights
    on a 2,400-row readout subset, and builds the kernel over all pooled rows.

What this writer does instead:

  * reads ``live.parquet`` and uses its real ``numerai_ticker`` strings;
  * refuses to run on a stale snapshot (the live era is dated; last week's
    file silently scores against the wrong universe);
  * standardises and fits on the same readout rows;
  * emits ``numerai_ticker,signal`` with every live ticker, ranked into (0, 1];
  * cross-checks its universe against ``live_example_preds.csv`` when present;
  * re-reads the file it just wrote and validates it before reporting success.

Round 1409 used alpha=1000 on 1,020 readout rows; the defaults here are the
evaluation conventions (2,400 rows over 20-per-era).  Both are overridable so a
configuration can be pinned explicitly rather than inherited by accident.

Usage:
    python write_live_submission.py --round 1412                # write only
    python write_live_submission.py --round 1412 --upload       # write and submit
    python write_live_submission.py --round 1412 --alpha 1000 --rows 1020
    python write_live_submission.py --live ../../data/Numerai/v6.0/live.parquet

Exit status is non-zero when any validation gate fails, so a caller can gate an
upload on it.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

LIVE_FILE = "live.parquet"
EXAMPLE_FILE = "live_example_preds.csv"
REQUIRED_COLUMNS = ("numerai_ticker", "signal")


# ---------------------------------------------------------------------------
# Live snapshot
# ---------------------------------------------------------------------------

def load_live(path: Path, features):
    """Read the live snapshot, keeping one era and only `features`.

    Returns (tickers, era, X float32).  Raises SystemExit when a model feature
    is absent, because a silently zero-filled column would corrupt the
    prediction without any error downstream.
    """
    import pyarrow.parquet as pq

    if not path.exists():
        raise SystemExit(
            f"live snapshot not found: {path}\n"
            f"Refresh it before writing a submission; nothing here fabricates it.")

    pf = pq.ParquetFile(path)
    names = set(pf.schema_arrow.names)
    missing = [c for c in features if c not in names]
    if missing:
        raise SystemExit(
            f"{len(missing)} model feature(s) absent from {path.name}: "
            f"{missing[:8]}{' ...' if len(missing) > 8 else ''}\n"
            f"The live snapshot and the fit features are from different vintages.")

    tbl = pf.read(columns=["numerai_ticker", "date"] + list(features))
    tickers = tbl.column("numerai_ticker").to_pandas().to_numpy()
    dates = pd.to_datetime(tbl.column("date").to_pandas()).values.astype("datetime64[D]")

    eras = np.unique(dates)
    if len(eras) > 1:
        keep = eras.max()
        print(f"  live snapshot holds {len(eras)} eras; using the latest ({keep})",
              flush=True)
        mask = dates == keep
        tickers = tickers[mask]
        rowsel = np.flatnonzero(mask)
    else:
        keep = eras[0]
        rowsel = np.arange(tbl.num_rows)

    X = np.empty((len(rowsel), len(features)), dtype=np.float32)
    for j, col in enumerate(features):
        vals = tbl.column(col).to_numpy(zero_copy_only=False)
        X[:, j] = np.asarray(vals, dtype=np.float64)[rowsel]
    del tbl
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return tickers, keep, X


# ---------------------------------------------------------------------------
# Model: ridge readout over era-spread rows
# ---------------------------------------------------------------------------

def fit_ridge(X_ro: np.ndarray, y_ro: np.ndarray, alpha: float):
    """Ridge in the dual, standardised, with the intercept removed.

    `mu`/`sd` come from the same rows the weights are fit on -- the previous
    writer pooled every row for the scale but not for the fit.
    """
    mu = X_ro.mean(0)
    sd = X_ro.std(0)
    sd[sd < 1e-6] = 1.0
    Z = (X_ro - mu) / sd                  # (n, p)
    K = Z @ Z.T                           # (n, n), readout rows only
    K[np.diag_indices_from(K)] += float(alpha)
    yc = y_ro - y_ro.mean()
    w = Z.T @ np.linalg.solve(K, yc)      # (p,)
    return w, mu, sd, float(y_ro.mean()), float(np.std(yc))


def rank_to_unit(pred: np.ndarray) -> np.ndarray:
    """Rank-scale to (0, 1].  Numerai scores rank correlation, so this is
    information-preserving; it only makes the file uniform like the example."""
    order = np.argsort(pred, kind="stable")
    ranks = np.empty(len(pred), dtype=np.float64)
    ranks[order] = np.arange(1, len(pred) + 1)
    return ranks / (len(pred) + 1.0)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate(out_file: Path, live_tickers: np.ndarray,
             example_file: Path | None) -> dict:
    """Re-read the written file and assert everything Numerai needs."""
    problems = []

    df = pd.read_csv(out_file)
    if tuple(df.columns) != REQUIRED_COLUMNS:
        problems.append(f"header is {tuple(df.columns)}, expected {REQUIRED_COLUMNS}")

    n_rows = len(df)
    if n_rows != len(live_tickers):
        problems.append(f"{n_rows} rows written vs {len(live_tickers)} live tickers")

    n_unique = df["numerai_ticker"].nunique()
    if n_unique != n_rows:
        problems.append(f"{n_rows - n_unique} duplicate ticker(s)")

    missing = set(live_tickers) - set(df["numerai_ticker"])
    if missing:
        problems.append(f"{len(missing)} live ticker(s) missing, e.g. "
                        f"{sorted(missing)[:3]}")

    sig = df["signal"].to_numpy(dtype=np.float64)
    if not np.isfinite(sig).all():
        problems.append(f"{int((~np.isfinite(sig)).sum())} non-finite signal(s)")
    else:
        if sig.min() <= 0.0 or sig.max() > 1.0:
            problems.append(f"signal outside (0, 1]: [{sig.min():.6g}, {sig.max():.6g}]")
        if np.unique(sig).size < n_rows:
            problems.append("signals contain ties")

    report = {
        "rows": int(n_rows),
        "unique_tickers": int(n_unique),
        "signal_min": float(sig.min()),
        "signal_max": float(sig.max()),
        "signal_std": float(sig.std()),
        "no_nan": bool(np.isfinite(sig).all()),
    }

    # Universe agreement with the round's example predictions is the cheapest
    # proof the snapshot is the one the round is actually scored on.
    if example_file is not None and example_file.exists():
        ex = pd.read_csv(example_file)
        ex_set = set(ex["numerai_ticker"])
        only_ours = len(set(df["numerai_ticker"]) - ex_set)
        only_theirs = len(ex_set - set(df["numerai_ticker"]))
        report["example_tickers"] = len(ex_set)
        report["only_in_submission"] = only_ours
        report["only_in_example"] = only_theirs
        if only_ours or only_theirs:
            problems.append(
                f"universe differs from {example_file.name}: "
                f"+{only_ours} only ours, +{only_theirs} only example")

        merged = df.merge(ex, on="numerai_ticker", suffixes=("_ours", "_ex"))
        if len(merged) > 2 and merged["signal_ours"].nunique() > 1:
            corr = float(pd.Series(merged["signal_ours"]).corr(
                pd.Series(merged["signal_ex"]), method="spearman"))
            report["signal_correlation_to_example"] = corr
    else:
        report["example_tickers"] = None
        report["signal_correlation_to_example"] = None

    return {"problems": problems, "report": report}


# ---------------------------------------------------------------------------
# Upload
# ---------------------------------------------------------------------------

def upload_submission(out_file: Path, env_file: Path | None, model_id: str | None,
                     data_datestamp: int | None) -> str:
    """Push the validated CSV to Numerai and return the submission id.

    Credentials come from --env-file (default NMR-API-KEY.env beside this
    script) or the environment.  With one model slot on the account the model
    id is inferred; more than one must be named explicitly.
    """
    from numerapi import NumerAPI

    from fetch_numerai_data import load_credentials

    pub, sec = load_credentials(env_file)
    if not (pub and sec):
        raise SystemExit(
            "upload needs NUMERAI_PUBLIC_ID and NUMERAI_SECRET_KEY "
            f"(looked in {env_file} and the environment).")

    api = NumerAPI(public_id=pub, secret_key=sec)

    model = model_id or os.environ.get("NUMERAI_MODEL_ID")
    if not model:
        models = api.get_models() or {}
        if len(models) == 1:
            name, model = next(iter(models.items()))
            print(f"  model id inferred from the single model slot: {name} ({model})",
                  flush=True)
        elif not models:
            raise SystemExit("no model slot on this account; create one on numer.ai")
        else:
            raise SystemExit(
                f"{len(models)} models on this account; pass --model-id. Options: "
                + ", ".join(f"{n}={i}" for n, i in models.items()))

    print(f"  uploading {out_file.name} ...", flush=True)
    sub_id = api.upload_predictions(str(out_file), model_id=model,
                                    data_datestamp=data_datestamp)
    print(f"  uploaded: submission id {sub_id}", flush=True)
    return sub_id


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(
        description="Write a valid numerai_ticker,signal submission from live.parquet")
    ap.add_argument("--live", type=Path, default=None,
                    help="path to live.parquet (default: <data root>/live.parquet)")
    ap.add_argument("--out", type=Path, default=None,
                    help="output CSV (default: submissions/live_<era>.csv)")
    ap.add_argument("--round", type=int, default=None,
                    help="Numerai round number, used only in the output filename/meta")
    ap.add_argument("--alpha", type=float, default=1000.0,
                    help="ridge alpha (default: 1000.0, the round-1409 setting)")
    ap.add_argument("--rows", type=int, default=2400,
                    help="readout rows spread over eras (default: 2400)")
    ap.add_argument("--per-era", type=int, default=20,
                    help="readout row cap per era (default: 20)")
    ap.add_argument("--n-tickers", type=int, default=320,
                    help="ticker oven size for the fit (default: 320)")
    ap.add_argument("--max-age-days", type=int, default=7,
                    help="refuse a live snapshot older than this (default: 7)")
    ap.add_argument("--allow-stale", action="store_true",
                    help="write the file even if the live era is old")
    ap.add_argument("--upload", action="store_true",
                    help="upload the validated file to Numerai")
    ap.add_argument("--env-file", type=Path, default=HERE / "NMR-API-KEY.env",
                    help="file holding the Numerai credentials")
    ap.add_argument("--model-id", default=None,
                    help="Numerai model id (inferred when the account has one slot)")
    ap.add_argument("--data-datestamp", type=int, default=None,
                    help="override the round data datestamp for the upload")
    args = ap.parse_args()

    from run_phantom_numerai_eval import (          # noqa: E402  (heavy import)
        DATA_ROOT, GA_FILE, GA_FIT_END, feature_list, load_slice,
        select_by_era, select_tickers,
    )

    live_path = args.live or (DATA_ROOT / LIVE_FILE)
    features = feature_list(DATA_ROOT)
    print(f"  live snapshot: {live_path}", flush=True)
    print(f"  features: {len(features)}", flush=True)

    tickers, era, X_live = load_live(live_path, features)
    print(f"  era: {era} | tickers: {len(tickers)}", flush=True)

    # ── Staleness gate ────────────────────────────────────────────────
    today = np.datetime64(datetime.now(timezone.utc).date(), "D")
    age = int((today - era).astype(int))
    print(f"  live era age: {age} day(s)", flush=True)
    if age > args.max_age_days and not args.allow_stale:
        raise SystemExit(
            f"live snapshot is {age} days old (limit {args.max_age_days}).\n"
            f"A submission is scored against the round's own universe, so this "
            f"file would be for a closed round.\n"
            f"Refresh live.parquet, or pass --allow-stale for a dry run.")

    # ── Fit readout ───────────────────────────────────────────────────
    print("  fitting: loading readout slice ...", flush=True)
    oven = select_tickers(DATA_ROOT, args.n_tickers)
    X_tr, y_tr, d_tr, _ = load_slice(DATA_ROOT, "train_2016-2018_small.parquet",
                                     features, oven)
    X_ga, y_ga, d_ga, _ = load_slice(DATA_ROOT, GA_FILE, features, oven)

    ro_src = d_ga <= GA_FIT_END
    X_all = np.concatenate([X_tr, X_ga[ro_src]], axis=0)
    y_all = np.concatenate([y_tr, y_ga[ro_src]], axis=0)
    d_all = np.concatenate([d_tr, d_ga[ro_src]], axis=0)
    del X_tr, X_ga, y_tr, y_ga, d_tr, d_ga

    idx = select_by_era(d_all, args.rows, max(1, args.per_era), 0)
    X_ro, y_ro = X_all[idx], y_all[idx]
    print(f"  readout: {len(idx)} rows over {len(np.unique(d_all[idx]))} eras",
          flush=True)

    w, mu, sd, y_mean, y_sd = fit_ridge(X_ro, y_ro, args.alpha)
    print(f"  ridge: alpha={args.alpha:g} | ||w||={np.linalg.norm(w):.4f} "
          f"| y_sd={y_sd:.6f}", flush=True)

    # A degenerate weight vector means the fit collapsed; refuse rather than
    # upload a constant rank order.
    if not np.isfinite(w).all():
        raise SystemExit("weights contain non-finite values")
    if np.linalg.norm(w) < 1e-9:
        raise SystemExit("weights collapsed to (near) zero; refusing to write")

    # ── Predict the live era ──────────────────────────────────────────
    Z_live = (X_live - mu) / sd
    raw = Z_live @ w
    if not np.isfinite(raw).all():
        raise SystemExit("live prediction contains non-finite values")
    if np.unique(raw).size < 2:
        raise SystemExit("live prediction is constant; refusing to write")
    signal = rank_to_unit(raw)

    # ── Write ─────────────────────────────────────────────────────────
    out_file = args.out
    if out_file is None:
        stem = f"live_round{args.round}" if args.round else f"live_{era}"
        out_file = HERE / "submissions" / f"{stem}.csv"
    out_file.parent.mkdir(parents=True, exist_ok=True)

    pd.DataFrame({"numerai_ticker": tickers, "signal": signal}).to_csv(
        out_file, index=False, encoding="utf-8", float_format="%.8f")
    print(f"  wrote {out_file}", flush=True)

    # ── Validate what landed on disk ──────────────────────────────────
    example = DATA_ROOT / EXAMPLE_FILE
    check = validate(out_file, tickers, example)
    rep = check["report"]
    print("\n  validation:")
    for k in ("rows", "unique_tickers", "no_nan", "signal_min", "signal_max",
              "example_tickers", "signal_correlation_to_example"):
        print(f"    {k}: {rep[k]}")

    meta = {
        "model": "phantom-ridge-readout",
        "alpha": args.alpha,
        "features": len(features),
        "readout_rows": int(len(idx)),
        "readout_eras": int(len(np.unique(d_all[idx]))),
        "live_era": str(era),
        "live_era_age_days": age,
        "round": args.round,
        "weight_norm": float(np.linalg.norm(w)),
        "checks": rep,
        "written_utc": datetime.now(timezone.utc).isoformat(),
        "source_snapshot": str(live_path),
    }
    meta_file = out_file.with_name(out_file.stem + "_meta.json")
    meta_file.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"  wrote {meta_file}", flush=True)

    if check["problems"]:
        print("\n  FAILED validation:", flush=True)
        for p in check["problems"]:
            print(f"    - {p}", flush=True)
        return 1

    print("\n  OK: file is submittable.", flush=True)

    if args.upload:
        # Never upload a file this script has not just validated.
        sub_id = upload_submission(out_file, args.env_file, args.model_id,
                                   args.data_datestamp)
        meta["submission_id"] = sub_id
        meta_file.write_text(json.dumps(meta, indent=2, default=str),
                             encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
