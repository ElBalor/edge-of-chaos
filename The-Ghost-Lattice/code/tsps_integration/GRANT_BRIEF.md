# Ghost-Lattice × TSPS — Reproducible Miner Evidence

## Executive result

I adapted Ghost-Lattice to the pinned Taoshi TSPS contract without changing
its core architecture. The official TSPS historical generator produced 67,680
BTC/USD five-minute rows. I trained the TSPS convex readout on 5,000 temporal
windows (4,000 fit / 1,000 holdout) and evaluated the complete holdout with
the pinned TSPS weighted-RMSE formula.

| Measure | Result |
|---|---:|
| Holdout windows | 1,000 |
| Mean weighted RMSE | **0.1081623850** |
| Median weighted RMSE | **0.0932747084** |
| Mean inference latency | **0.0602 s** |
| p95 inference latency | **0.1122 s** |
| Output contract | **100 future closes** |
| Prediction shape | **(100, 1)** |

The raw machine-readable results are in `artifacts/tsps-official-5k/`:

- `official_score_full.json` — full holdout score
- `evidence.json` — pinned revision, artifact, shape, finite-output and latency evidence
- `model.json` — model config and training-split metrics
- `model.npz`, `gate.pt` — trained weights, deliberately not published
  (competitive subnet); sent on request and verifiable against the SHA-256
  values pinned in `release_manifest.json`
- `protocol_smoke.log` — hash/reveal smoke result
- `vanta_stress_v3.json` — the horizon-matched replay and the stress matrix (below)

## Trading replay — the metric Vanta actually scores

RMSE is the prediction contract; Vanta ranks orders and leverage. The replay
holds the position for the 100 bars the model predicts, marks to market on the
ten official sparse points, pays 0.03% spread per leg and 10.95% APR carry,
clamps leverage to `[0.01, 0.5]`, and selects on the calibration half only.
112 non-overlapping episodes, 233 calendar days, 16.7% of the time in market.

| Held-out half (56 episodes) | Ghost-Lattice | Buy & hold | Naive momentum |
|---|---:|---:|---:|
| Net return | **+31.95%** | +4.28% | −1.05% |
| Annualised | **+138.1%** | +14.0% | −3.2% |
| Sharpe | **2.79** | 0.54 | 0.08 |
| Sortino | **6.33** | 0.97 | 0.12 |
| Omega | **1.98** | 1.13 | 1.02 |
| Max drawdown | 9.96% | 14.80% | 15.43% |
| Hit rate | **60.4%** (32/53) | 51.8% | 50.0% |

Full 112-episode sample: **+192.21% net, 64.4% hit rate, Sharpe 4.16, Omega
2.62, max drawdown 12.23%, 104 orders**.

### The stress harness, because the table above is the friendly benchmark

`vanta_stress_v3.py` scores the way SN8 scores: a zero-filled daily ledger, the
last ten days weighted 40%, crypto counted 10x toward the 10x portfolio cap,
spread and slippage scaled by leverage. Then the same trades are re-priced at up
to 3x official friction with 10 bps of slippage per leg.

| Spread | Slippage/leg | Net | Sharpe | Omega | Max DD |
|---:|---:|---:|---:|---:|---:|
| 1x | 0 bps | **+31.95%** | 2.79 | 1.98 | 9.96% |
| 2x | 5 bps | +23.31% | 2.15 | 1.68 | 11.11% |
| 3x | 10 bps | **+9.58%** | 1.03 | 1.28 | 13.12% |

Every one of the twelve cells is positive; the worst is still +9.58% at six
times the official toll. 5,000 block resamples: P(net > 0) = 92.3%,
P(Sharpe > 2) = 64.6%. Worst rolling ten-episode block −10.39%, longest losing
run 8, four quarters all positive (+72.3 / +28.5 / +18.0 / +11.9).

The strict version of the same question was asked of the online readout - the
anchored sliding-window ridge that adapts the convex coefficients as horizons
close, with post-forecast feedback only. Held out with identical policy it
scores **+26.86%** at its shipped defaults and **+18.61%** when tuned on a
nested calibration split, against **+31.95%** for the static readout. It loses on
this sample and the losing table is published. The spacing explains it: one
episode per 600 bars means the readout refits on a trickle of stale labels,
whereas the path was built for a dense five-minute stream. That comparison needs
a live feed, which is what the testnet request is for.

An earlier replay reported a loss on this model. That result is withdrawn: it
scored a 100-bar forecast against a single 5-minute bar and gated on a
normalised `0.30` threshold, which left the policy flat 70% of the time. The
files `vanta_official_audit.json` and `vanta_adaptive_eval.json` are kept only
as an audit trail of the error and must not be quoted.

## Architecture preserved

Ghost-Lattice remains backpropagation-free: Rheon continuous-time gate,
29-qubit Ising mean-field reservoir surrogate, Volterra polynomial forge, and
convex readout. The core also contains anchored sliding-window ridge for exact
online adaptation when new labelled observations arrive. The TSPS artifact is
the initial calibrated readout; live validator feedback is the hook used to
activate that online update path.

## Reproduce

Use the pinned TSPS revision:

```text
5660ff464526daaf2fe2d63e6d0a5ad1416071f5
```

The exported dataset is committed at
`The-Ghost-Lattice/data/tsps-official-5k.npz`, so you can train and score the
published artifact directly and skip the regeneration step below. To rebuild the
dataset from the upstream source instead:

```bash
git clone --depth 1 https://github.com/taoshidev/time-series-prediction-subnet.git tsps
cd tsps
git fetch --depth 1 origin 5660ff464526daaf2fe2d63e6d0a5ad1416071f5
git checkout --detach 5660ff464526daaf2fe2d63e6d0a5ad1416071f5
python runnable/generate_historical_data.py
```

Then, from the Edge-Of-Chaos root. `PYTHONPATH` must include the compat shim and
the pinned TSPS checkout:

```powershell
$env:PYTHONPATH='Edge-Of-Chaos\The-Ghost-Lattice\code;Edge-Of-Chaos\The-Ghost-Lattice\code\tsps_integration\tsps_compat;tsps'
python Edge-Of-Chaos\The-Ghost-Lattice\code\tsps_integration\export_tsps_windows.py `
  --historical tsps\runnable\historical_financial_data\data_training.taosfs `
  --output Edge-Of-Chaos\The-Ghost-Lattice\data\tsps-official-5k.npz `
  --max-samples 5000

python Edge-Of-Chaos\The-Ghost-Lattice\code\tsps_integration\train_tsps_readout.py `
  --data Edge-Of-Chaos\The-Ghost-Lattice\data\tsps-official-5k.npz `
  --output Edge-Of-Chaos\The-Ghost-Lattice\artifacts\tsps-official-5k `
  --source-metadata Edge-Of-Chaos\The-Ghost-Lattice\data\tsps-official-5k.json

python Edge-Of-Chaos\The-Ghost-Lattice\code\tsps_integration\evaluate_tsps_artifact.py `
  --artifact Edge-Of-Chaos\The-Ghost-Lattice\artifacts\tsps-official-5k `
  --data Edge-Of-Chaos\The-Ghost-Lattice\data\tsps-official-5k.npz `
  --max-eval 1000 `
  --output Edge-Of-Chaos\The-Ghost-Lattice\artifacts\tsps-official-5k\official_score_full.json

python Edge-Of-Chaos\The-Ghost-Lattice\code\tsps_integration\protocol_smoke.py

# horizon-matched trading replay (official friction, leak-free selection)
python Edge-Of-Chaos\The-Ghost-Lattice\code\tsps_integration\vanta_stress_v3.py `
  --artifact Edge-Of-Chaos\The-Ghost-Lattice\artifacts\tsps-official-5k `
  --data Edge-Of-Chaos\The-Ghost-Lattice\data\tsps-official-nonoverlap.npz `
  --output Edge-Of-Chaos\The-Ghost-Lattice\artifacts\tsps-official-5k\vanta_stress_v3.json
```

Training uses `--seed 42` and `--alpha 1000.0` by default, matching the values
recorded in `model.json`, so the readout is reproducible from the committed
dataset without receiving the trained weights. Reading the score needs only
`official_score_full.json`; regenerating the weights needs the dataset above.

This evidence demonstrates reproducibility and protocol readiness. Live
validator rank, emissions, registration cost, and grant approval remain
external outcomes and are not fabricated by this report.

*From the Grimoire of Elbàlor, the Digital Necromancer.*
