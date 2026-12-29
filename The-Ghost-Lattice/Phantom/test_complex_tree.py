#!/usr/bin/env python3
"""Gap-17 walk-forward backtest: complex decision tree vs ridge readouts.

Uses the same live-era sandbox as sandbox_gap.py:
  - validation_current_small.parquet, top 320 tickers
  - 8 walk-forward folds over the last 32 labeled eras, in blocks of 4
  - 17-era label gap (training eras end 17 eras before the test block)
  - CP^28 features: window 5, n_taps 4, seed 42, rho 0.6, projection OFF
    (the live phantom feature build: 10092 columns)

Compares:
  * starlabxai baseline: ridge on 100 raw features, std, alpha 1000
  * phantom ridge readout on CP^28 features, std, alpha 100 / 1000
  * complex decision tree configs (closed-form leaves, residual boosting)

Evaluation only. No live files are touched and nothing is uploaded.
Outputs numerai_v6_complex_tree_test.json beside this script.
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import ghost_lattice as gl
import ghost_lattice.complex_decision_tree as cdt
from run_phantom_numerai_eval import ticker_windows
from sandbox_sweep import (ROOT, FILE, TARGET, feature_list, load_oven,
                           era_metrics, norm_features)
from sandbox_gap import make_gap_folds

POOL_CAP = 60           # rows per era in the shared feature pool
TRAIN_SPAN = 17         # labels end 17 eras before the test block
RES_CFG = {"seed": 42, "rho": 0.6, "project": False, "window": 5, "n_taps": 4}
FEAT_CHUNK = 256

TREE_CFGS = [
    # reference winner from the first pass (obs-only, depth 3, 25 trees)
    {"name": "d3_t25_e05_c40", "max_depth": 3, "n_trees": 25,
     "eta": 0.05, "cap": 40, "lam": 20.0, "use_phase_features": False},
    {"name": "d3_t50_e02_c40", "max_depth": 3, "n_trees": 50,
     "eta": 0.02, "cap": 40, "lam": 20.0, "use_phase_features": False},
    {"name": "d2_t50_e05_c40", "max_depth": 2, "n_trees": 50,
     "eta": 0.05, "cap": 40, "lam": 20.0, "use_phase_features": False},
    {"name": "d3_t25_e05_c20", "max_depth": 3, "n_trees": 25,
     "eta": 0.05, "cap": 20, "lam": 20.0, "use_phase_features": False},
    {"name": "d3_t50_e05_c20", "max_depth": 3, "n_trees": 50,
     "eta": 0.05, "cap": 20, "lam": 20.0, "use_phase_features": False},
    {"name": "d3_t25_e05_c40_lam50", "max_depth": 3, "n_trees": 25,
     "eta": 0.05, "cap": 40, "lam": 50.0, "use_phase_features": False},
    {"name": "d3_t25_e05_c40_mf512", "max_depth": 3, "n_trees": 25,
     "eta": 0.05, "cap": 40, "lam": 20.0, "max_features_per_node": 512,
     "use_phase_features": False},
    {"name": "d4_t50_e02_c20", "max_depth": 4, "n_trees": 50,
     "eta": 0.02, "cap": 20, "lam": 20.0, "use_phase_features": False},
]


def sample_pool_rows(pool_dates, train_eras, cap, seed):
    picks = []
    for j, e in enumerate(train_eras):
        idx = np.flatnonzero(pool_dates == e)
        if len(idx) > cap:
            rng = np.random.default_rng(seed + j)
            idx = rng.choice(idx, size=cap, replace=False)
        picks.extend(idx.tolist())
    return np.asarray(sorted(picks), dtype=np.int64)


def kernel_ridge_pred(Ztr, ytr, Zte, alpha):
    Ktr = (Ztr.astype(np.float32) @ Ztr.astype(np.float32).T).astype(np.float64)
    Kte = (Zte.astype(np.float32) @ Ztr.astype(np.float32).T).astype(np.float64)
    yc = ytr.astype(np.float64) - ytr.mean()
    Ktr[np.diag_indices_from(Ktr)] += float(alpha)
    coef = np.linalg.solve(Ktr, yc)
    return float(ytr.mean()) + Kte @ coef


def summarize(rows, keys):
    agg = {}
    for r in rows:
        k = tuple(r[x] for x in keys)
        agg.setdefault(k, []).append(r)
    out = []
    for k, rs in agg.items():
        rs = sorted(rs, key=lambda r: r["fold"])
        corrs = [x["corr"] for x in rs]
        out.append({
            "key": k,
            "corr": float(np.mean(corrs)),
            "median": float(np.median(corrs)),
            "fnc": float(np.mean([x["fnc"] for x in rs])),
            "sharpe": float(np.mean([x["sharpe"] for x in rs])),
            "min_fold": float(min(corrs)),
            "pos": float(np.mean([c > 0 for c in corrs])),
            "folds": len(rs),
        })
    out.sort(key=lambda t: -t["corr"])
    return out


def main():
    t_all = time.time()
    keys = pd.read_parquet(ROOT / FILE,
                           columns=["date", "numerai_ticker", TARGET])
    vc = keys["numerai_ticker"].value_counts()
    top = vc.head(320).index.tolist()
    del keys, vc
    gc.collect()

    feats = feature_list(ROOT)
    X, y, dates, tickers = load_oven(ROOT, feats, ticker_list=top)
    folds = make_gap_folds(dates, y)
    labeled = np.unique(dates[np.isfinite(y)])
    print(f"rows {len(y)} eras {len(labeled)} folds {len(folds)} "
          f"test {folds[0]['test_eras'][0]}..{folds[-1]['test_eras'][-1]}",
          flush=True)

    # ---- shared pool: all eras used by any fold (train span 17 + test eras)
    pool_eras = set()
    for f in folds:
        pool_eras.update(f["test_eras"].tolist())
        tr = f["train_labeled"]
        pool_eras.update(tr[-TRAIN_SPAN:].tolist())
    pool_eras = sorted(pool_eras)
    rng = np.random.default_rng(0)
    parts = []
    for e in pool_eras:
        idx = np.flatnonzero((dates == e) & np.isfinite(y))
        if idx.size == 0:
            continue
        if idx.size > POOL_CAP:
            idx = rng.choice(idx, size=POOL_CAP, replace=False)
        parts.append(np.sort(idx))
    pool_idx = np.concatenate(parts)
    print(f"pool: {len(pool_eras)} eras, {len(pool_idx)} rows", flush=True)

    # ---- windows -> CP^28 features (projection OFF, n_taps 4 = 10092 cols)
    t0 = time.time()
    widx = ticker_windows(dates, tickers, RES_CFG["window"])[pool_idx]
    W = X[widx]
    del widx
    gc.collect()
    F_parts = []
    for s in range(0, len(W), FEAT_CHUNK):
        f = gl.complex_features(W[s:s + FEAT_CHUNK],
                                n_taps=RES_CFG["n_taps"],
                                seed=RES_CFG["seed"], rho=RES_CFG["rho"],
                                project_every_step=RES_CFG["project"])
        F_parts.append(f.astype(np.float32))
    F = np.concatenate(F_parts, axis=0)
    del F_parts, W
    gc.collect()
    print(f"featurised pool {F.shape} in {time.time()-t0:.0f}s", flush=True)

    pool_dates = dates[pool_idx]
    pool_y = y[pool_idx].astype(np.float64)
    pool_Xraw = X[pool_idx].astype(np.float32)
    del X, y, dates, tickers
    gc.collect()

    baseline_rows = []
    tree_rows = []

    for fi, f in enumerate(folds):
        te_pos = np.flatnonzero(np.isin(pool_dates, f["test_eras"]) &
                                np.isfinite(pool_y))
        F_te = F[te_pos]
        y_te = pool_y[te_pos]
        d_te = pool_dates[te_pos]
        Xraw_te = pool_Xraw[te_pos]
        train_eras = f["train_labeled"][-TRAIN_SPAN:]
        tr_by_cap = {cap: sample_pool_rows(pool_dates, train_eras, cap,
                                           seed=fi * 100) for cap in (40, 20)}
        print(f"fold {fi+1}: train {pool_dates[tr_by_cap[40]].min()}.."
              f"{pool_dates[tr_by_cap[40]].max()} test {d_te.min()}..{d_te.max()} "
              f"train_rows {len(tr_by_cap[40])}/{len(tr_by_cap[20])} "
              f"test_rows {len(te_pos)}", flush=True)

        # ---- baselines
        for cap, tr_pos in tr_by_cap.items():
            y_tr = pool_y[tr_pos]
            # starlabxai: raw 100 features, std, alpha 1000
            Ztr, Zte = norm_features(pool_Xraw[tr_pos], Xraw_te, "std")
            pred = kernel_ridge_pred(Ztr, y_tr, Zte, 1000.0)
            m = era_metrics(d_te, pred, y_te, Xraw_te)
            baseline_rows.append({"model": "starlabxai", "fold": fi + 1,
                                  "cap": cap, "alpha": 1000.0, **m})
            # phantom ridge readout: CP^28 features, std, alpha 100 / 1000
            ZtrF, ZteF = norm_features(F[tr_pos], F_te, "std")
            for alpha in (100.0, 1000.0):
                predF = kernel_ridge_pred(ZtrF, y_tr, ZteF, alpha)
                mF = era_metrics(d_te, predF, y_te, Xraw_te)
                baseline_rows.append({"model": "phantom_ridge", "fold": fi + 1,
                                      "cap": cap, "alpha": alpha, **mF})

        # ---- complex decision tree configs
        for cfg in TREE_CFGS:
            cap = cfg["cap"]
            tr_pos = tr_by_cap[cap]
            R_tr = F[tr_pos]
            y_tr = pool_y[tr_pos]
            era_tr = pool_dates[tr_pos]
            init_tr = init_te = None
            if cfg.get("ridge_init"):
                mu = R_tr.mean(0)
                sd = R_tr.std(0)
                sd[sd < 1e-6] = 1.0
                Ztr = ((R_tr - mu) / sd).astype(np.float32)
                Zte = ((F_te - mu) / sd).astype(np.float32)
                init_tr = kernel_ridge_pred(Ztr, y_tr, Ztr, 1000.0)
                init_te = kernel_ridge_pred(Ztr, y_tr, Zte, 1000.0)
            t0 = time.time()
            pred, info = cdt.fit_complex_tree_boost(
                R_tr, y_tr, F_te, era_tr,
                projection=RES_CFG["project"],
                max_depth=cfg["max_depth"],
                n_trees=cfg["n_trees"],
                eta=cfg["eta"],
                subsample_era=cfg.get("subsample_era", 0.8),
                subsample_features=cfg.get("subsample_features", 0.5),
                max_features_per_node=cfg.get("max_features_per_node", 256),
                min_child_samples=cfg.get("min_child_samples", 10),
                lam=cfg.get("lam", 20.0),
                use_phase_features=cfg.get("use_phase_features", True),
                init_train=init_tr, init_test=init_te,
                rng_seed=42 + fi, return_info=True,
            )
            secs = time.time() - t0
            m = era_metrics(d_te, pred, y_te, Xraw_te)
            m.update({
                "seconds": round(secs, 2),
                "mse_before": info["mse_before"],
                "mse_after": info["mse_after"],
                "n_features_total": info["n_features_total"],
                "mean_leaves": float(np.mean([t["leaves"] for t in info["trees"]])),
                "obs_splits": int(sum(t["obs_splits"] for t in info["trees"])),
                "phase_splits": int(sum(t["phase_splits"] for t in info["trees"])),
            })
            tree_rows.append({"model": "complex_tree", "cfg": cfg["name"],
                              "fold": fi + 1, "cap": cap, **m})
            print(f"  {cfg['name']}: corr {m['corr']:+.4f} fnc {m['fnc']:+.4f} "
                  f"leaves {m['mean_leaves']:.1f} obs/ph "
                  f"{m['obs_splits']}/{m['phase_splits']} ({secs:.1f}s)",
                  flush=True)

    print("\n=== baselines ===", flush=True)
    base_sum = summarize(baseline_rows, ("model", "cap", "alpha"))
    for t in base_sum:
        print(f"  {t['key']}: corr {t['corr']:+.4f} med {t['median']:+.4f} "
              f"fnc {t['fnc']:+.4f} sharpe {t['sharpe']:+.2f} "
              f"min {t['min_fold']:+.4f} pos {t['pos']:.2f}", flush=True)
    print("\n=== complex decision tree configs ===", flush=True)
    tree_sum = summarize(tree_rows, ("cfg",))
    for t in tree_sum:
        print(f"  {t['key'][0]}: corr {t['corr']:+.4f} med {t['median']:+.4f} "
              f"fnc {t['fnc']:+.4f} sharpe {t['sharpe']:+.2f} "
              f"min {t['min_fold']:+.4f} pos {t['pos']:.2f} "
              f"folds {t['folds']}", flush=True)

    out = {
        "setup": {
            "file": FILE, "universe": "top320", "pool_cap": POOL_CAP,
            "train_span": TRAIN_SPAN, "gap": 17,
            "features": "CP^28 observables, projection OFF, window 5, "
                        "n_taps 4, seed 42, rho 0.6",
            "pool_shape": list(F.shape),
            "folds": [{"test_eras": [str(x) for x in f["test_eras"]],
                       "train_end": str(f["train_labeled"][-1])}
                      for f in folds],
        },
        "baselines": baseline_rows,
        "complex_tree": tree_rows,
        "summary": {"baselines": base_sum, "complex_tree": tree_sum},
        "runtime_seconds": round(time.time() - t_all, 1),
    }
    Path(HERE / "numerai_v6_complex_tree_test.json").write_text(
        json.dumps(out, indent=2, default=str), encoding="utf-8")
    print(f"\nwrote numerai_v6_complex_tree_test.json "
          f"in {time.time()-t_all:.0f}s", flush=True)


if __name__ == "__main__":
    main()
