#!/usr/bin/env python3
"""Ship a compact per-submission feature-exposure snapshot.

The deck computes feature exposures by correlating a submission's signal with
the live feature matrix (`data/Numerai/v6.0/live.parquet`). That parquet is
gitignored, so a deployed deck cannot do the join and the exposure chart is
empty.

This script precomputes the same Pearson loadings for every archived
submission CSV and writes a small JSON artifact next to the dashboard. The
server falls back to it when the parquet is absent.

Usage:
    python live_feature_snapshot.py
    python live_feature_snapshot.py --force
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

APP_DIR = Path(__file__).resolve().parent
PROJECT = APP_DIR.parent
REPO = PROJECT.parent
SUB_DIR = PROJECT / "Phantom" / "submissions"
DATA_ROOT = Path(os.environ.get(
    "GL_DATA_DIR", REPO / "data" / "Numerai" / "v6.0"))
OUT_PATH = APP_DIR / "data" / "live_feature_snapshot.json"
TOP_N = 16


def read_signal(path: Path):
    tickers: List[str] = []
    values: List[float] = []
    with path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            try:
                tickers.append(row["numerai_ticker"])
                values.append(float(row["signal"]))
            except (KeyError, TypeError, ValueError):
                continue
    return tickers, np.asarray(values, dtype="float64")


def read_features():
    import pyarrow.parquet as pq

    path = DATA_ROOT / "live.parquet"
    if not path.exists():
        raise SystemExit(f"missing live snapshot: {path}")

    pf = pq.ParquetFile(path)
    names = [n for n in pf.schema_arrow.names if n.startswith("feature_")]
    frame = pf.read(columns=["numerai_ticker"] + names).to_pandas()
    frame = frame.drop_duplicates("numerai_ticker").set_index("numerai_ticker")
    numeric = frame.select_dtypes(include=["number"])
    return path, list(numeric.columns), numeric


def loadings_for(tickers, signal, features, numeric) -> Dict[str, Any]:
    joined = numeric.reindex(tickers)
    X = joined.to_numpy(dtype="float32")
    ok = np.isfinite(X).any(axis=1)
    if ok.sum() < 100:
        return {"rows": int(ok.sum()), "loadings": []}

    X = X[ok]
    s = signal[ok]
    s = s - s.mean()
    s_sd = s.std() or 1.0

    mu = np.nanmean(X, axis=0)
    sd = np.nanstd(X, axis=0)
    sd[sd == 0] = np.nan
    centered = np.nan_to_num(X - mu, nan=0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = (centered.T @ s) / (len(s) * sd * s_sd)
    corr = np.nan_to_num(corr, nan=0.0)

    order = np.argsort(-np.abs(corr))[:TOP_N]
    return {
        "rows": int(len(s)),
        "loadings": [
            {
                "feature": features[j],
                "corr": round(float(corr[j]), 5),
                "coverage": round(float(np.isfinite(X[:, j]).mean()), 4),
            }
            for j in order
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT_PATH)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.out.exists() and not args.force:
        print(f"{args.out} exists; use --force to rebuild")
        return 0

    snapshot_path, features, numeric = read_features()
    print(f"{snapshot_path.name}: {len(features)} numeric features, "
          f"{len(numeric):,} tickers")

    files: Dict[str, Any] = {}
    for csv_path in sorted(SUB_DIR.glob("*.csv")):
        tickers, signal = read_signal(csv_path)
        if not tickers:
            print(f"  {csv_path.name}: no rows")
            continue
        result = loadings_for(tickers, signal, features, numeric)
        if not result["loadings"]:
            print(f"  {csv_path.name}: too little ticker overlap")
            continue
        files[csv_path.name] = {
            "round": csv_path.stem.split("round")[-1].lstrip("_") or csv_path.stem,
            "tickers": len(tickers),
            "rows": result["rows"],
            "loadings": result["loadings"],
            "note": (f"{len(features)} live features · {result['rows']:,} matched "
                     f"tickers · archived snapshot"),
        }
        top = result["loadings"][0]
        print(f"  {csv_path.name}: {result['rows']:,} rows, "
              f"top {top['feature']} {top['corr']:+.3f}")

    if not files:
        raise SystemExit("no submission overlapped the live snapshot")

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "snapshot": {
            "file": snapshot_path.name,
            "features": len(features),
            "tickers": int(len(numeric)),
        },
        "method": ("Pearson correlation between each archived submission's "
                   "signal and the live feature matrix, top 16 by absolute "
                   "loading. Computed once; not recomputed on the server."),
        "files": files,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {args.out} ({args.out.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
