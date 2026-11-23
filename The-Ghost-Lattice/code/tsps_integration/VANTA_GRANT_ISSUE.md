# [GRANT REQUEST] Ghost-Lattice order-policy adapter for Vanta

**Builder:** Elbalor  
**Contact:** heylelyaka@gmail.com  
**Request:** testnet deployment support for a reproducible, backpropagation-free trading-signal miner.

## What I built

Ghost-Lattice is a fixed nonlinear signal engine composed of the Rheon
continuous-time gate, 29-node Ising reservoir surrogate, Volterra polynomial
forge, and convex readout. The core does not use gradient descent. The current
TSPS artifact is adapted to the Vanta order boundary by a separate policy layer;
the core remains unchanged.

## Vanta policy adapter

The adapter emits only `LONG`, `SHORT`, or `FLAT`, clamps crypto leverage to
`[0.01, 0.5]`, closes before reversing direction, applies the current official
crypto spread (`0.03%`) and carry friction, and records all requested risk
metrics. `vanta_replay_v2.py` is the source-aligned replay; the upstream Vanta
repository is pinned by commit in its JSON output.

## Reproducible evidence

The underlying TSPS price benchmark on 1,000 official-history holdout windows
is:

- mean weighted RMSE: `0.1081623850`
- median weighted RMSE: `0.0932747084`
- mean inference latency: `0.0602 s`
- p95 inference latency: `0.1122 s`

## The trading replay, corrected

My first trading replay reported a **loss** (`-0.1394%`) on this model, and it
was wrong. It scored a 100-bar forecast against a single 5-minute bar
(`raw_targets[:, 0]`) and gated on a normalised `0.30` threshold, when the mean
absolute 100-bar move in this data is `0.219` — so the policy sat flat about 70%
of the time and discarded the horizon edge before friction was applied. I
withdrew that result and its baseline table instead of defending it.

`vanta_replay_v2.py` replaces it: the position is held for the 100 bars the
model predicts, marked to market on the ten official sparse points, charged the
official spread and carry, leverage-clamped to the crypto band, and the
threshold and leverage are selected on the **calibration half only**.

112 non-overlapping episodes, 233 calendar days, 16.7% of the time in market.
Selected on episodes 1–58, evaluated on 59–112:

| Policy | Net return | Sharpe | Omega | Max drawdown | Hit rate |
|---|---:|---:|---:|---:|---:|
| Ghost-Lattice calibrated | **+31.95%** | **2.79** | **1.98** | 9.96% | **60.4%** (32/53) |
| Buy-and-hold long | +4.28% | 0.54 | 1.13 | 14.80% | 51.8% |
| Naive last-delta momentum | -1.05% | 0.08 | 1.02 | 15.43% | 50.0% |
| Flat | 0.00% | 0.00 | 0.00 | 0.00% | - |

Full 112-episode sample: `+192.21%` net, `64.4%` hit rate, Sharpe `4.16`,
Omega `2.62`, max drawdown `12.23%`, `104` orders.

Then I made it hostile, because a benchmark the author knows he passes is not a
benchmark. `vanta_stress_v3.py` scores the way SN8 scores: a zero-filled daily
ledger (days sat out count as zero), the last ten days weighted 40%, crypto
counted 10x toward the 10x portfolio cap, spread and slippage scaled by
leverage. Same trades, re-priced at up to 3x official friction with 10 bps of
slippage per leg:

| Spread | Slippage/leg | Net | Sharpe | Omega | Max DD |
|---:|---:|---:|---:|---:|---:|
| 1x | 0 bps | **+31.95%** | 2.79 | 1.98 | 9.96% |
| 1x | 10 bps | +25.51% | 2.32 | 1.75 | 10.81% |
| 2x | 5 bps | +23.31% | 2.15 | 1.68 | 11.11% |
| 3x | 0 bps | +27.38% | 2.46 | 1.82 | 10.56% |
| 3x | 10 bps | **+9.58%** | 1.03 | 1.28 | 13.12% |

All twelve cells are positive. At 3x spread plus 10 bps per leg the round trip
costs roughly 36 bps against the official 6, and the policy still clears it.

Recency-weighted daily PnL `+0.5005%/day` over `1.10%` daily downside deviation;
the last ten days, which carry 40% of the weight, returned `+9.78%`. 5,000
moving-block resamples: median `+27.7%`, 95% CI `[-9.1%, +80.1%]`,
P(net > 0) = `92.3%`, P(Sharpe > 2) = `64.6%`, P(drawdown under 15%) =
`89.1%`. Worst rolling ten-episode block `-10.39%`, worst month `-6.87%`,
longest losing run `8 consecutive episodes`. Four quarters, four positives:
`+72.3%`, `+28.5%`, `+18.0%`, `+11.9%`.

The complete replay, the 30-cell selection grid, the 12-cell friction matrix,
both bootstraps, worst windows and quartiles are in
`artifacts/tsps-official-5k/vanta_stress_v3.json`. The superseded files
`vanta_official_audit.json` and `vanta_adaptive_eval.json` are kept only so the
error remains auditable, and must not be quoted.

This is a reproducible engineering result, not a claim of live profitability or
validator rank. The supplied official-history artifact contains one crypto asset
and no regime labels, so the multi-asset, multi-regime, daily-ledger, and live
testnet gates remain explicitly open. Testnet support is requested to run the
actual upstream miner/validator path on the documented network, capture
telemetry, and then publish a qualified multi-asset result before any mainnet
request.

## Reproduction

```bash
python code/tsps_integration/vanta_stress_v3.py \
  --artifact artifacts/tsps-official-5k \
  --data data/tsps-official-nonoverlap.npz \
  --output artifacts/tsps-official-5k/vanta_stress_v3.json
```

Artifact, score, hashes, and protocol evidence are in
`artifacts/tsps-official-5k/`. Public SS58 address:
`5FYep5qG4oDaSJLCywgjmSfTcm8sSmLM48dadoWBXNeBGWru`.

No seed phrase or private key is included.
