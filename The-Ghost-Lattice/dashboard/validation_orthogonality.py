#!/usr/bin/env python3
"""Measure validation-era orthogonality against Numerai's published references.

The live `corr_w_meta_model` score only exists after a submission is scored.
This script answers the same question historically: how similar are Phantom's
predictions to the crowd/benchmark on eras the model did not fit?

Reference files (all published for v6.0):

  validation_example_preds.parquet       example model predictions
  validation_benchmark_models.parquet    lgbm_jupiter_60 benchmark
  meta_model.parquet                     used automatically if present

Numerai no longer serves `meta_model.parquet` for the current datasets (the
v5.0 request returns "file does not exist"), so the example model is the
published crowd proxy. The JSON records which references were actually used.

Usage:
    python validation_orthogonality.py
    python validation_orthogonality.py --since 2026-02-06 --per-era 1000
    python validation_orthogonality.py --all-eras --force
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

APP_DIR = Path(__file__).resolve().parent
PROJECT = APP_DIR.parent            # The-Ghost-Lattice
REPO = PROJECT.parent               # Edge-Of-Chaos
CODE_DIR = PROJECT / "code"
DATA_ROOT = Path(os.environ.get(
    "GL_DATA_DIR", REPO / "data" / "Numerai" / "v6.0"))
STATE_DIR = Path(os.environ.get(
    "GL_STATE_DIR", CODE_DIR / "live_state_recent"))
OUT_PATH = APP_DIR / "data" / "validation_orthogonality.json"
VALIDATION_FILE = "validation_current_small.parquet"

# The retrain holdout begins here; later eras were never fitted.
HOLDOUT_START = "2026-02-06"


def load_model():
    sys.path.insert(0, str(CODE_DIR))
    from ghost_lattice_live import LiveModel

    return LiveModel.load(STATE_DIR, device="cpu")


def sample_validation(model, since: Optional[str], per_era: int):
    import pyarrow.parquet as pq

    path = DATA_ROOT / VALIDATION_FILE
    if not path.exists():
        raise SystemExit(f"missing validation snapshot: {path}")

    pf = pq.ParquetFile(path)
    missing = [c for c in model.features if c not in pf.schema_arrow.names]
    if missing:
        raise SystemExit(
            f"{len(missing)} model feature(s) absent from {path.name}: {missing[:5]}")

    # Stream row groups: the current validation snapshot holds 2.75M rows and
    # reading every feature into pandas at once costs gigabytes.
    chunks = []
    cut = pd.Timestamp(since) if since else None
    for batch in pf.iter_batches(
            batch_size=150_000,
            columns=["date", "numerai_ticker"] + list(model.features)):
        part = batch.to_pandas()
        part["date"] = pd.to_datetime(part["date"]).dt.normalize()
        if cut is not None:
            part = part[part["date"] >= cut]
        if part.empty:
            continue
        # Complete feature rows only: a NaN would propagate through the forge.
        part = part.dropna(subset=list(model.features))
        if not part.empty:
            chunks.append(part)
    if not chunks:
        raise SystemExit(f"no validation rows on/after {since}")
    frame = pd.concat(chunks, ignore_index=True)
    del chunks
    frame = frame.sort_values(["date", "numerai_ticker"])
    if per_era and per_era > 0:
        frame = frame.groupby("date", group_keys=False).head(per_era)

    return frame.reset_index(drop=True)


def predict(model, frame) -> np.ndarray:
    X = frame[list(model.features)].to_numpy(dtype="float32")
    out = np.empty(len(frame), dtype="float64")
    step = 2000
    started = time.time()
    for i in range(0, len(frame), step):
        out[i:i + step] = model.predict(X[i:i + step], chunk=200)
        if i and i % 20000 < step:
            print(f"    predicted {i:,}/{len(frame):,} "
                  f"({time.time() - started:.0f}s)", flush=True)
    return out


def load_reference(name: str, column: str) -> Optional[pd.DataFrame]:
    import pyarrow.parquet as pq

    path = DATA_ROOT / name
    if not path.exists():
        print(f"  {name}: absent", flush=True)
        return None
    names = pq.ParquetFile(path).schema_arrow.names
    if column not in names:
        print(f"  {name}: no `{column}` column", flush=True)
        return None

    frame = pq.ParquetFile(path).read(
        columns=["date", "numerai_ticker", column]).to_pandas()
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
    frame = frame.rename(columns={column: "reference"})
    frame = frame.dropna(subset=["reference"])
    return frame


def per_era_corr(pred: pd.DataFrame, ref: pd.DataFrame, min_rows: int) -> List[Dict]:
    merged = pred.merge(ref, on=["date", "numerai_ticker"], how="inner")
    rows: List[Dict] = []
    for era, group in merged.groupby("date", sort=True):
        if len(group) < min_rows:
            continue
        corr = group["prediction"].corr(group["reference"], method="spearman")
        if pd.isna(corr):
            continue
        rows.append({
            "date": pd.Timestamp(era).strftime("%Y-%m-%d"),
            "n": int(len(group)),
            "corr": round(float(corr), 6),
        })
    return rows


def summarise(series: List[Dict]) -> Dict:
    if not series:
        return {"n_eras": 0}
    values = np.array([r["corr"] for r in series], dtype="float64")
    return {
        "n_eras": int(len(values)),
        "mean": round(float(values.mean()), 6),
        "std": round(float(values.std(ddof=1)) if len(values) > 1 else 0.0, 6),
        "min": round(float(values.min()), 6),
        "max": round(float(values.max()), 6),
        "hit_rate": round(float((values > 0).mean()), 4),
        "mean_abs": round(float(np.abs(values).mean()), 6),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default=HOLDOUT_START,
                    help=f"first era (default {HOLDOUT_START}, the retrain holdout)")
    ap.add_argument("--all-eras", action="store_true",
                    help="use every validation era instead of the holdout window")
    ap.add_argument("--per-era", type=int, default=1000,
                    help="max rows per era (default 1000; 0 = all rows)")
    ap.add_argument("--min-rows", type=int, default=100,
                    help="skip eras with fewer joined rows than this")
    ap.add_argument("--out", type=Path, default=OUT_PATH)
    ap.add_argument("--force", action="store_true",
                    help="rebuild even if the output JSON exists")
    args = ap.parse_args()

    if args.out.exists() and not args.force:
        print(f"{args.out} exists; use --force to rebuild", flush=True)
        return 0

    since = None if args.all_eras else args.since
    print(f"model state: {STATE_DIR}", flush=True)
    model = load_model()

    print(f"reading {VALIDATION_FILE} since {since or 'the beginning'} …", flush=True)
    frame = sample_validation(model, since, args.per_era)
    print(f"  {len(frame):,} rows over {frame['date'].nunique()} eras", flush=True)

    print("scoring Phantom on validation …", flush=True)
    frame["prediction"] = predict(model, frame)
    pred = frame[["date", "numerai_ticker", "prediction"]]
    print(f"  done in {len(pred):,} rows", flush=True)

    candidates = [
        ("meta_model", "Published meta model", "meta_model.parquet", "numerai_meta_model"),
        ("example_model", "Example model (crowd proxy)", "validation_example_preds.parquet", "signal"),
        ("jupiter_benchmark", "Jupiter benchmark (lgbm)",
         "validation_benchmark_models.parquet", "lgbm_jupiter_60"),
    ]

    references = []
    for key, label, filename, column in candidates:
        print(f"reference: {filename} [{column}]", flush=True)
        ref = load_reference(filename, column)
        if ref is None:
            continue
        series = per_era_corr(pred, ref, args.min_rows)
        summary = summarise(series)
        if not series:
            print("  no overlapping eras", flush=True)
            continue
        references.append({
            "key": key,
            "label": label,
            "file": filename,
            "column": column,
            "summary": summary,
            "series": series,
        })
        print(f"  mean {summary['mean']:+.4f} over {summary['n_eras']} eras", flush=True)

    if not references:
        raise SystemExit("no reference file produced overlapping eras")

    # v6.0 ships the example predictions and the lgbm benchmark as identical
    # series; collapse duplicates so the panel does not pretend they are two
    # independent checks.
    unique = []
    collapsed = []
    for ref in references:
        twin = next((u for u in unique if u["series"] == ref["series"]), None)
        if twin is None:
            unique.append(ref)
        else:
            twin["label"] = "Example model / Jupiter benchmark"
            twin.setdefault("aliases", []).append(ref["file"])
            collapsed.append(ref["file"])
    references = unique

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": "ghost-lattice-qnn",
        "state_dir": str(STATE_DIR),
        "validation_file": VALIDATION_FILE,
        "window": {
            "since": pd.Timestamp(pred["date"].min()).strftime("%Y-%m-%d"),
            "through": pd.Timestamp(pred["date"].max()).strftime("%Y-%m-%d"),
            "eras": int(pred["date"].nunique()),
            "rows": int(len(pred)),
            "rows_per_era_cap": args.per_era,
            "out_of_sample": bool(since and str(since) >= HOLDOUT_START),
        },
        "references": references,
        "notes": [
            "Per-era Spearman correlation between Phantom and each published "
            "reference, not the live corr_w_meta_model score.",
            "Numerai no longer publishes meta_model.parquet for v6.0; the "
            "example model is the available crowd proxy. The builder uses "
            "meta_model.parquet automatically if it is ever present.",
            "Low correlation is a similarity measure, not evidence of alpha.",
            *(["Identical published series collapsed: " + ", ".join(collapsed)]
              if collapsed else []),
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
