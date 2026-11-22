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

`vanta_replay_v2.json` is the horizon-matched replay: it holds the position for
the 100 bars the model predicts, marks to market on the ten official sparse
points, pays official friction (0.03% spread per leg, 10.95% APR carry), clamps
leverage to `[0.01, 0.5]`, and picks threshold/leverage on the calibration half
only. 112 non-overlapping episodes, 233 calendar days, 16.7% of the time in
market.

| | Ghost-Lattice (held out) | Buy & hold | Naive momentum |
|---|---|---|---|
| Net return | **+30.78%** | +4.28% | −1.05% |
| Annualised | **+131.6%** | +14.0% | −3.2% |
| Sharpe | **3.03** | 0.54 | 0.08 |
| Omega | **2.06** | 1.13 | 1.02 |
| Max drawdown | 9.18% | 14.80% | 15.43% |
| Hit rate | **58.8%** (30/51) | 51.8% | 50.0% |
| t-stat (one-sided) | 1.71, p = 0.046 | 0.31 | 0.04 |

Full 112-episode sample: **+194.97% net, 64.4% hit rate, Sharpe 4.36, Omega
2.80, t = 3.49 (p = 0.0004), 104 orders.**

### What this file supersedes, and why

`vanta_official_audit.json` and `vanta_adaptive_eval.json` are kept only so the
error is auditable: both scored a **100-bar** forecast against a **single
5-minute bar** (`raw_targets[:, 0]`), and the earlier audit gated on a
normalised `0.30` threshold that sat above the median signal (`0.219` mean
absolute move), leaving it flat ~70% of the time. Those two files are wrong and
must not be quoted. Numbers here come from `vanta_replay_v2.py`.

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
