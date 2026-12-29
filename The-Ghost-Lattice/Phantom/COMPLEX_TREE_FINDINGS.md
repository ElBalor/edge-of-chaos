# Complex decision tree backtest — findings (2026-12-29)

Evaluation only on the labeled live-era sandbox
(`validation_current_small.parquet`, top 320 tickers). No live files were
touched and nothing was uploaded.

Script: `test_complex_tree.py`
Model: `ghost_lattice/complex_decision_tree.py`
Output: `numerai_v6_complex_tree_test.json`

## What was wrong in the first prototype

The old `complex_decision_tree.py` could not be trusted as a tree:

1. Each "tree" fit the raw target `y`, not the residual. Boosting did nothing.
2. It grew only a stump (depth 1) even when `max_depth=4` was requested.
3. The CART split search checked only the 20 lowest sorted values, so almost
   every threshold sat near the minimum of the feature.
4. Era subsampling was a placeholder and never masked rows.
5. Projection ON and OFF produced identical predictions because both tests
   used the same OFF feature matrix.
6. Leaves used the raw mean instead of a residual readout, and 20 stumps took
   346 seconds on 2720 rows.

## Fixed model

Gradient-free and closed-form:

- Recursive tree, depth up to 4, split search over 7 quantile thresholds per
  candidate feature with vectorised gain computation.
- Each tree fits the residual of a closed-form baseline (target mean by
  default, or an optional ridge fit).
- Leaf value = `sum(residual_leaf) / (N_leaf + lam)` with `lam=20`.
- Residual boosting: `y_hat += eta * tree`, with era and feature subsampling
  per tree and a random feature subset per node (`max_features_per_node`).
- Optional wrapped coherence phase features `atan2(Im, Re)` of the 406 CP^28
  coherence pairs per tap/block. Tested and OFF by default: they hurt.

## Backtest setup

- 8 walk-forward folds, last 32 labeled eras in blocks of 4
  (test 2026-01-16 .. 2026-08-21).
- 17-era label gap: training eras end 17 eras before each test block.
- CP^28 features: window 5, n_taps 4, seed 42, rho 0.6, projection OFF
  (10092 columns). Shared pool: 66 eras, 3960 rows, 60 rows/era.
- Metric: mean per-era Spearman with `target_jupiter_60` ("corr") and FNC.
- Runtime for the full sweep: 113 s.

## Results (8 folds, sorted by mean corr)

| Model / config | Mean corr | Median | FNC | Sharpe | Min fold | Folds > 0 |
|---|---|---|---|---|---|---|
| phantom ridge, std, alpha 100, cap 20 | +0.0619 | +0.0636 | +0.175 | +0.46 | -0.0228 | 7/8 |
| complex tree d3, 50 trees, eta 0.02, cap 40 | +0.0495 | +0.0448 | +0.226 | +0.63 | -0.0684 | 6/8 |
| starlabxai ridge, std, alpha 1000, cap 40 | +0.0490 | +0.0307 | +0.270 | +0.57 | -0.0090 | 7/8 |
| complex tree d3, 25 trees, eta 0.05, cap 40 | +0.0458 | +0.0553 | +0.257 | +0.33 | -0.0960 | 7/8 |
| phantom ridge, std, alpha 1000, cap 20 | +0.0456 | +0.0094 | +0.203 | +0.42 | -0.0139 | 5/8 |
| complex tree d3, 25 trees, eta 0.05, lam 50, cap 40 | +0.0403 | +0.0248 | +0.303 | +0.65 | -0.0881 | 6/8 |
| complex tree d4, 50 trees, eta 0.02, cap 20 | +0.0296 | +0.0130 | +0.244 | +0.38 | -0.0522 | 5/8 |
| complex tree d2, 50 trees, eta 0.05, cap 40 | +0.0260 | +0.0371 | +0.289 | +0.39 | -0.0762 | 6/8 |
| complex tree d3, 25 trees, eta 0.05, mf 512, cap 40 | +0.0246 | +0.0161 | +0.243 | +0.23 | -0.0800 | 4/8 |
| complex tree d3, 50 trees, eta 0.05, cap 20 | +0.0179 | +0.0147 | +0.233 | +0.16 | -0.1250 | 4/8 |
| complex tree d3, 25 trees, eta 0.05, cap 20 | +0.0120 | +0.0014 | +0.236 | +0.24 | -0.1031 | 4/8 |
| phantom ridge, std, alpha 1000, cap 40 (current live) | +0.0056 | +0.0081 | +0.204 | +0.12 | -0.1716 | 4/8 |

First pass with wrapped phase features on (d3, 25 trees, eta 0.05, cap 40):
+0.0064 mean corr, 3/8 folds positive. Without phase features the same
configuration scored +0.0458. Phase splits overfit with small readout rows.

## Verdict

- The complex decision tree now works and is positive in 6–7 of 8 folds.
- Best tree config (+0.0495) ties the starlabxai ridge baseline (+0.0490)
  and is far above the current live phantom ridge readout (+0.0056).
- It does **not** clearly beat the best ridge readout on CP^28 features
  (std, alpha 100, cap 20: +0.0619), which remains the simplest winner.
- The current live phantom config (std, alpha 1000, cap 40) is the weak one
  in this backtest, not the tree.
- These are per-era target Spearman numbers, not live `corr_w_meta` scores.
  One day of live meta score remains noisy and needs more rounds.
