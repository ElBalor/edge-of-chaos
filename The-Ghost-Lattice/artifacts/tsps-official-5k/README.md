# tsps-official-5k — what is here and how to read it

Official-history evaluation of the Ghost-Lattice TSPS miner against the pinned
contract revision `5660ff464526daaf2fe2d63e6d0a5ad1416071f5`.

## The headline number

`official_score_full.json`, produced by the pinned upstream
`Scoring.calculate_weighted_rmse` at `k=0.1` over 1,000 held-out windows:

| Metric | Value |
|---|---|
| Mean weighted RMSE | `0.10816238500768612` |
| Median weighted RMSE | `0.09327470841174158` |
| Sparse RMSE (k=0.1) | `0.24412631717736794` |
| Latency mean / p95 / max | `0.0602 s` / `0.1122 s` / `0.3556 s` |

This is an **offline** holdout score. It is not live validator rank and not
emissions.

## The trading replay (what Vanta actually pays on)

Two files, in order of how much they will be attacked.

`vanta_stress_v3.json` is the authority: it scores the way SN8 scores (zero-filled
daily ledger, last ten days weighted 40%, crypto counted 10x toward the 10x
portfolio cap, spread and slippage scaled by leverage) and then re-prices every
trade at up to 3x official friction with 10 bps of slippage per leg.

Held-out half (56 episodes, 118 calendar days, 53 orders, 60.4% hit):

| Spread | Slippage/leg | Net | Sharpe | Omega | Max DD |
|---:|---:|---:|---:|---:|---:|
| 1x | 0 bps | **+31.95%** | 2.79 | 1.98 | 9.96% |
| 1x | 10 bps | +25.51% | 2.32 | 1.75 | 10.81% |
| 2x | 5 bps | +23.31% | 2.15 | 1.68 | 11.11% |
| 3x | 0 bps | +27.38% | 2.46 | 1.82 | 10.56% |
| 3x | 10 bps | **+9.58%** | 1.03 | 1.28 | 13.12% |

All twelve cells are positive; the full matrix is in the file. Recency-weighted
daily PnL `+0.5005%/day` against `1.10%` daily downside deviation; last ten days
`+9.78%`. 5,000 moving-block resamples: P(net > 0) = `92.3%`, P(Sharpe > 2) =
`64.6%`, P(drawdown under 15%) = `89.1%`. Worst rolling ten-episode block
`-10.39%`, worst month `-6.87%`, longest losing run `8`. Four quarters, four
positives: `+72.3%`, `+28.5%`, `+18.0%`, `+11.9%`. Full 112-episode sample:
`+192.21%` net, Sharpe `4.16`, Omega `2.62`, max drawdown `12.23%`.

`vanta_replay_v2.json` is the earlier horizon-matched replay, kept as the record
of the fix: hold the 100-bar horizon, mark to market on the ten official sparse
points, official friction, leverage in `[0.01, 0.5]`, threshold and leverage
chosen on the calibration half only. It ranks candidates by raw return, so it
selects a slightly different threshold than v3 (which ranks by the SN8-shaped
recency score); where the two disagree, v3 is the number of record.

| v2, held out (56 episodes) | Ghost-Lattice | Buy & hold | Naive momentum |
|---|---|---|---|
| Net return | **+30.78%** | +4.28% | -1.05% |
| Sharpe | **3.03** | 0.54 | 0.08 |
| Omega | **2.06** | 1.13 | 1.02 |
| Max drawdown | 9.18% | 14.80% | 15.43% |
| Hit rate | **58.8%** (30/51) | 51.8% | 50.0% |

### The adaptive readout, and why it is not the headline

`OnlineAdaptiveTSPSReadout` is the live path: frozen core, one anchored
sliding-window ridge per sparse horizon, exact dual refit whenever a horizon
closes, feedback only after the forecast it follows. Two files measure it against
the static readout with identical policy, friction and holdout:

| Readout | Net | Sharpe | Max DD |
|---|---:|---:|---:|
| Static (tuned ridge, published artifact) | **+31.95%** | **2.79** | **9.96%** |
| Adaptive, shipped defaults | +26.86% | 2.43 | 16.96% |
| Adaptive, tuned on a nested calibration split (108 configs) | +18.61% | 1.81 | 15.32% |

`vanta_adaptive_vs_static.json` is the A/B; `vanta_adaptive_tune.json` holds the
108-configuration sweep, its winner (`window 32`, `anchor_weight 0`,
`alpha 100`, `refit_every 1`), the +53.95% it earned on the tuning block, and the
+18.61% it returned out of sample. The adaptive path loses at this sample
spacing because one episode per 600 bars gives it a trickle of stale labels; a
dense five-minute feed is the only place its advantage can be measured, which is
exactly what a testnet run supplies.

### What these files supersede, and why

`vanta_official_audit.json` and `vanta_adaptive_eval.json` are kept only so the
error is auditable: both scored a **100-bar** forecast against a **single
5-minute bar** (`raw_targets[:, 0]`), and the earlier audit gated on a
normalised `0.30` threshold that sat above the median signal (`0.219` mean
absolute move), leaving it flat ~70% of the time. Those two files are wrong and
must not be quoted.

## Three numbers that will look inconsistent, and why they are not

A reviewer comparing these files will find figures that do not match. Each one
measures a different thing:

| Where | Value | What it actually is |
|---|---|---|
| `official_score_full.json` | sparse RMSE `0.2441` | Official evaluator, 1,000-window temporal holdout, `k=0.1` |
| `model.json` → `validation_rmse_sparse` | `0.2793` | Training-time validation split (4,000 train / 1,000 validation), a **different and harsher** split than the official holdout |
| `evidence.json` → `latency_mean_seconds` | `0.1311 s` (p95 `0.2051 s`) | Three adapter smoke runs including serialization overhead, not the 1,000-window scoring loop |
| `official_score_full.json` → latency | `0.0602 s` (p95 `0.1122 s`) | Per-window inference inside the official scoring loop |

`0.2793` is the honest training-split number; `0.2441` is the official holdout
number. They are reported separately on purpose rather than quoting the better
one alone.

## Files that are published, and files that are not

Published here so the score can be inspected:

- `official_score_full.json` — the official evaluator output
- `official_score.json` — the abbreviated copy of the same run
- `evidence.json` — machine-readable protocol and latency record
- `protocol_smoke.log` — hash/reveal contract smoke output
- `model.json` — model config and training-split metrics
- `release_manifest.json` — SHA-256 for every artifact, plus the `safety` block
- `vanta_stress_v3.json` — the SN8-shaped stress harness: 30-cell selection
  grid, 12-cell friction matrix, both bootstraps, worst windows, quartiles
- `vanta_replay_v2.json` — full threshold × leverage grid and the held-out
  trading metrics, including the baselines

Deliberately **not** in this public repo, because they are trained weights on a
competitive subnet:

- `gate.pt`
- `model.npz`
- `ghost-lattice-tsps-release.zip` (bundle containing both)

Their SHA-256 values are published in `release_manifest.json`, so a file
received privately can be verified byte-for-byte against this record. Send a
request to `heylelyaka@gmail.com` and the weights and the exact command that
produced `official_score_full.json` go out directly.

## A note on the paths inside the JSON files

`official_score_full.json`, `evidence.json` and `model.json` contain absolute
paths from the machine the run happened on (`C:\Users\...\The-Ghost-Lattice\...`).
They were left byte-identical on purpose: their SHA-256 values are published and
pinned in `release_manifest.json`, and editing the files to tidy the paths would
break that hash chain. The paths are runner metadata, not results.

## Reproducing

`../tsps_integration/GRANT_BRIEF.md` has the exact commands, including the
pinned-revision checkout, the historical-data regeneration, and the readout
training step. Expect 10–15 minutes on a normal laptop.
