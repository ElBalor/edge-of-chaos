#!/usr/bin/env python3
"""Build the Phantom slot submission with the complex decision tree readout.

The phantom model slot (id e0fb9591-2169-4c2a-8644-1df5f576da09) now uses the
complex boosted decision tree on CP^28 observables with projection OFF:

  * depth <= 3, 50 trees, shrinkage eta 0.02
  * closed-form shrunk leaves: sum(residual_leaf) / (N_leaf + lam), lam = 20
  * residual baseline = readout target mean (no ridge init)
  * wrapped coherence phase features OFF
  * readout = last labeled span in the history snapshot, 40 rows per era
    (680 rows over 17 eras; same row sample as the ridge phantom readout)

This was the best complex-tree config in the gap-17 backtest:
+0.0495 mean per-era Spearman, 6/8 folds positive (COMPLEX_TREE_FINDINGS.md).

Nothing here uses gradients. ``live_submit.py`` is not touched.

Usage
-----
    python generate_tree_live.py --round 1430
    python generate_tree_live.py --round 1430 --upload   # needs consent

Default output: ``submissions/phantom_round<N>.csv`` and its ``_meta.json``.
Exit codes: 0 ok, 1 validation failed.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import ghost_lattice as gl  # noqa: E402
import ghost_lattice.complex_decision_tree as cdt  # noqa: E402
from write_live_submission import upload_submission  # noqa: E402
from generate_round1409 import (  # noqa: E402
    FEAT_CHUNK, HISTORY_FILE, READOUT_CAP, READOUT_ROWS, READOUT_SEED,
    READOUT_SPAN, WINDOW, data_root, feature_names, load_history_slim,
    load_live, rank_signal, readout_sample, stack_windows, validate,
    write_submission,
)

# Best complex-tree config from the gap-17 backtest (test_complex_tree.py).
TREE_CFG = {
    "max_depth": 3,
    "n_trees": 50,
    "eta": 0.02,
    "subsample_era": 0.8,
    "subsample_features": 0.5,
    "max_features_per_node": 256,
    "min_child_samples": 10,
    "lam": 20.0,
    "n_cuts": 7,
    "use_phase_features": False,
    "projection": False,
    "rng_seed": 42,
}
RES_CFG = {"seed": 42, "rho": 0.6, "projection": False, "window": WINDOW,
           "n_taps": 4}
PHANTOM_MODEL_ID = "e0fb9591-2169-4c2a-8644-1df5f576da09"


def featurize(windows: np.ndarray) -> np.ndarray:
    """CP^28 features, projection OFF, explicit tap config (10092 columns)."""
    out = []
    for s in range(0, len(windows), FEAT_CHUNK):
        out.append(
            gl.complex_features(
                windows[s:s + FEAT_CHUNK],
                n_taps=RES_CFG["n_taps"],
                seed=RES_CFG["seed"],
                rho=RES_CFG["rho"],
                project_every_step=False,
            ).astype(np.float32)
        )
    return np.concatenate(out, axis=0)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Build a Phantom slot submission with the complex tree readout"
    )
    ap.add_argument("--round", type=int, required=True,
                    help="Numerai round number")
    ap.add_argument("--live-era", default=None,
                    help="live era YYYY-MM-DD (default: era in live.parquet)")
    ap.add_argument("--data-root", help="Numerai v6.0 snapshot directory")
    ap.add_argument("--live", help="live parquet (default <root>/live.parquet)")
    ap.add_argument("--history", help=f"history parquet (default {HISTORY_FILE})")
    ap.add_argument("--out", default=None,
                    help="output CSV (default submissions/phantom_round<N>.csv)")
    ap.add_argument("--meta", default=None,
                    help="output meta (default submissions/phantom_round<N>_meta.json)")
    ap.add_argument("--upload", action="store_true",
                    help="upload the validated file to the phantom model slot")
    ap.add_argument("--data-datestamp", type=int, default=None,
                    help="override data datestamp for upload")
    args = ap.parse_args()

    t0 = time.time()
    root = data_root(args.data_root)
    live_path = Path(args.live) if args.live else root / "live.parquet"
    hist_path = Path(args.history) if args.history else root / HISTORY_FILE

    features = feature_names(root, None)
    live = load_live(live_path, features)
    live_era = args.live_era or str(live["date"].iloc[0])
    print(f"live    {live_path.name}: {len(live)} rows, era {live_era}", flush=True)

    hist = load_history_slim(hist_path, features, live_era,
                             live["numerai_ticker"].to_numpy(), refit=True)
    # Sort once so readout positions and windows share one deterministic order.
    hist = hist.sort_values(["date", "numerai_ticker"], kind="stable").reset_index(drop=True)
    print(f"history {hist_path.name}: {len(hist)} rows loaded before {live_era}", flush=True)

    sample, y, eras = readout_sample(hist)
    print(f"readout {len(sample)} rows across {len(np.unique(eras))} eras "
          f"({eras.min()}..{eras.max()})", flush=True)

    train_windows, _ = stack_windows([hist], features, sample.index.to_numpy())
    F_ro = featurize(train_windows)
    del train_windows
    print(f"train features {F_ro.shape}", flush=True)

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
    del frame

    F_live = featurize(live_windows)
    del live_windows
    if F_live.shape[1] != F_ro.shape[1]:
        raise SystemExit(
            f"feature width mismatch: train {F_ro.shape[1]} vs live {F_live.shape[1]}"
        )
    print(f"live features {F_live.shape}", flush=True)

    pred, info = cdt.fit_complex_tree_boost(
        F_ro, y.astype(np.float64), F_live, eras,
        projection=TREE_CFG["projection"],
        max_depth=TREE_CFG["max_depth"],
        n_trees=TREE_CFG["n_trees"],
        eta=TREE_CFG["eta"],
        subsample_era=TREE_CFG["subsample_era"],
        subsample_features=TREE_CFG["subsample_features"],
        max_features_per_node=TREE_CFG["max_features_per_node"],
        min_child_samples=TREE_CFG["min_child_samples"],
        lam=TREE_CFG["lam"],
        n_cuts=TREE_CFG["n_cuts"],
        use_phase_features=TREE_CFG["use_phase_features"],
        rng_seed=TREE_CFG["rng_seed"],
        return_info=True,
    )
    del F_ro, F_live
    if not np.isfinite(pred).all():
        raise SystemExit("live prediction contains non-finite values")
    if np.unique(pred).size < 2:
        raise SystemExit("live prediction is constant; refusing to write")
    signal = rank_signal(pred)

    out_path = Path(args.out) if args.out else \
        HERE / "submissions" / f"phantom_round{args.round}.csv"
    meta_path = Path(args.meta) if args.meta else \
        HERE / "submissions" / f"phantom_round{args.round}_meta.json"
    example = None
    ex_path = root / "live_example_preds.csv"
    if ex_path.is_file():
        example = pd.read_csv(ex_path)
    checks = validate(live_tickers, signal, example)

    leaves = [t["leaves"] for t in info["trees"]]
    record = {
        "model": "phantom-complex-tree-cp28",
        "architecture": "complex boosted decision tree on CP28 (projection off)",
        "round": args.round,
        "projection": False,
        "alpha": None,
        "features": len(features),
        "window": WINDOW,
        "feature_columns": int(info["n_features_total"]),
        "tree": {**TREE_CFG, "res_cfg": RES_CFG},
        "tree_info": {
            "mean_leaves": float(np.mean(leaves)),
            "mse_before": info["mse_before"],
            "mse_after": info["mse_after"],
            "phase_splits": int(sum(t["phase_splits"] for t in info["trees"])),
            "obs_splits": int(sum(t["obs_splits"] for t in info["trees"])),
        },
        "readout_rows": READOUT_ROWS,
        "readout_rows_used": int(len(sample)),
        "readout_cap": READOUT_CAP,
        "readout_seed": READOUT_SEED,
        "readout_span": list(READOUT_SPAN),
        "readout_eras": [str(eras.min()), str(eras.max())],
        "readout_era_count": int(len(np.unique(eras))),
        "live_era": live_era,
        "live_rows": int(len(signal)),
        "checks": checks,
        "written_utc": datetime.now(timezone.utc).isoformat(),
        "seconds": round(time.time() - t0, 1),
    }
    write_submission(live_tickers, signal, out_path, meta_path, record)

    print(f"wrote   {out_path}  ({len(signal)} rows, {record['seconds']}s)", flush=True)
    print(f"meta    {meta_path}", flush=True)
    print(f"tree    leaves {record['tree_info']['mean_leaves']:.1f}  "
          f"mse {info['mse_before']:.6f} -> {info['mse_after']:.6f}", flush=True)
    if not (checks["no_nan"] and checks["in_unit_interval"]
            and checks["no_duplicates"]):
        print("checks FAILED", checks)
        return 1
    print("checks  ok: no NaN, in (0,1], unique tickers", flush=True)
    if "only_in_submission" in checks and (checks["only_in_submission"]
                                           or checks["only_in_example"]):
        print("WARNING: ticker universe differs from the round example", flush=True)
        return 1

    if args.upload:
        sub_id = upload_submission(out_path, HERE / "NMR-API-KEY.env",
                                   PHANTOM_MODEL_ID, args.data_datestamp)
        record["submission_id"] = sub_id
        meta_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
        print(f"submitted: {sub_id}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
