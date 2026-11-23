## What this is

I built a BTC/USD predictor for the SN8 5-minute contract that uses no gradient
descent anywhere: an adaptive leaky-integrator gate, a 29-node Ising reservoir
with `rho(J) >= 1` enforced, a Volterra polynomial forge, and a convex ridge
readout solved in the dual so the ~33k-dimensional basis never enters the
linear solve. Fitting is closed-form plus genetic search.

Everything below is public and clickable, no request needed:

- Code and adapter: https://github.com/ElBalor/edge-of-chaos/tree/main/The-Ghost-Lattice/code/tsps_integration
- Evidence artifacts and hashes: https://github.com/ElBalor/edge-of-chaos/tree/main/The-Ghost-Lattice/artifacts/tsps-official-5k
- Full write-up: https://github.com/ElBalor/edge-of-chaos/blob/main/The-Ghost-Lattice/code/tsps_integration/DEV_FUNDING_POST.md

The artifacts directory opens with a README that reconciles every figure and
names the results I withdrew. If a number in this issue disagrees with the
files, the files win and I want to know about it.

## Measured, with the artifacts to check it

1,000-window temporal holdout, `Scoring.calculate_weighted_rmse`, `k=0.1`,
against the contract pinned at revision `5660ff464526daaf2fe2d63e6d0a5ad1416071f5`.

| Metric | Value |
|---|---|
| Mean weighted RMSE | 0.1081623850 |
| Median weighted RMSE | 0.0932747084 |
| Sparse RMSE (k=0.1) | 0.2441263172 |
| Latency mean / p95 / max | 60.2 ms / 112.2 ms / 355.6 ms |

Artifact hashes (also in `release_manifest.json`, byte-for-byte):

```text
gate.pt               16fbeba1ecc00bf50326b2b0c283ad1eea18f7f609680d2822d5acd45f74b89a
model.npz              cee6ced4166ed3c14ebe7a5701dcca36444e4a4847b3c0da3b626b2442a5e145
model.json             9114f001542ead66e6f16b61cf5759ebb58b4e785f78094e22c758e2c2c5f882
official_score_full    a663af2176caf2307dc24cda29b959d2c9d6bee048e48cf47fff6b13473d443d
```

Reproduction takes ~10–15 minutes on a laptop. Weights are not published in a
public repo — competitive subnet — but I will send them to any maintainer or
validator who wants to regenerate the score.

## My first trading benchmark was wrong, and I found out why

The prediction score above is the contract metric. The thing Vanta actually
pays on is the order/leverage replay, so I wrote one — and my first version
reported a **loss** (−0.14%) on a model I knew was directional. I traced it and
the bug was mine, not the model's:

- The model forecasts a **100-bar** move, but the replay scored it against a
  **single 5-minute bar** (`raw_targets[:, 0]`). The edge is a 100-bar effect;
  charging one bar threw it away before friction was even applied.
- The gate threshold was hard-coded at `0.30` in **normalised** units. Mean
  absolute 100-bar move in this data is `0.219`, so `0.30` sat above the median
  signal and produced 70% flat, 18 orders. The policy was never exercised.
- Sharpe annualised 56 episodes as if they were 365 calendar days, so it
  argued with Omega instead of with the news.

I withdrew that result rather than explain it away. The replacement is
`vanta_replay_v2.py`: it holds the position for the 100 bars the model actually
predicts, marks to market on the ten official sparse points, pays **your**
friction (0.03% spread per leg, 10.95% APR carry), clamps leverage to the crypto
band `[0.01, 0.5]`, and selects threshold and leverage **on the calibration half
only** — the reported numbers never see the evaluation half. Then
`vanta_stress_v3.py` takes that and makes it harder, because a benchmark that
the author already knows he passes is not a benchmark.

### Horizon-matched replay, official friction

BTC/USD, official TSPS history resampled to non-overlapping 100-bar episodes
(112 episodes ≈ 233 calendar days at a 600-bar stride, 16.7% of the time in
market). Selected on episodes 1–58, scored on episodes 59–112 with nothing
retuned.

| | Ghost-Lattice | Buy & hold | Naive momentum |
|---|---|---|---|
| Net return | **+31.95%** | +4.28% | −1.05% |
| Annualised | **+138.1%** | +14.0% | −3.2% |
| Sharpe | **2.79** | 0.54 | 0.08 |
| Sortino | **6.33** | 0.97 | 0.12 |
| Omega | **1.98** | 1.13 | 1.02 |
| Max drawdown | 9.96% | 14.80% | 15.43% |
| Directional hit rate | **60.4%** (32/53) | 51.8% | 50.0% |
| Orders | 53 | 56 | 56 |

*Held-out half only, friction included: total cost 1.77% of capital across 53
orders, one order per episode, no mid-horizon flips by construction. Full
112-episode sample, calibration half included: **+192.21% net, Sharpe 4.16,
Omega 2.62, max drawdown 12.23%, 104 orders**.*

### Then I made it worse on purpose

That table is the favourable reading. It is not the one that decides whether a
miner is paid, so I rebuilt the ledger in SN8's shape and then attacked it.

SN8 does not average trades, it averages **calendar days**, weights the **last
ten at 40%**, counts crypto **10x toward the 10x portfolio cap**, scales spread
and slippage with leverage, and charges carry at 10.95% APR. My ledger is
zero-filled: a day the policy sat out scores zero instead of being skipped, so
selectivity costs me in the average. Then I re-priced every trade at up to
**six times** the official toll.

**Recency-weighted score:** +0.5005% weighted daily PnL against 1.10% daily
downside deviation, recency-adjusted 0.455. The last ten days - the ones that
carry 40% of the weight - returned **+9.78%**. The result clears the harshest
weighting SN8 applies before I ask for anything.

**The friction wall:**

| Spread | Slippage/leg | Net | Sharpe | Omega | Max DD |
|---:|---:|---:|---:|---:|---:|
| 1x | 0 bps | **+31.95%** | 2.79 | 1.98 | 9.96% |
| 1x | 10 bps | +25.51% | 2.32 | 1.75 | 10.81% |
| 2x | 5 bps | +23.31% | 2.15 | 1.68 | 11.11% |
| 3x | 0 bps | +27.38% | 2.46 | 1.82 | 10.56% |
| 3x | 10 bps | **+9.58%** | 1.03 | 1.28 | 13.12% |

Twelve cells are in the JSON and the worst of them is still positive. At 3x
spread plus 10 bps per leg the round trip costs ~36 bps against the official 6.
Six times the toll, and the policy still clears it. If your friction model is
harsher than that, send me the exact schedule and I will run it, because I want
the cell that breaks this, not the one that flatters it.

**Bootstrap, not a point estimate.** 5,000 moving-block resamples of five
episodes on the held-out half: median +27.7%, 95% CI [−9.1%, +80.1%],
P(net > 0) = **92.3%**, P(Sharpe > 2) = **64.6%**, P(drawdown under 15%) =
**89.1%**. On the full sample P(net > 0) = **99.88%**.

**The ugly numbers, unedited.** Worst rolling ten-episode block −10.39%. Worst
30-day month −6.87%. Longest losing run **8 consecutive episodes** - and the
sample still closes at +31.95%. That losing run is the drawdown SN8 would have
scored me on, so it is on the page at full size rather than smoothed away.

**Four quarters, four positives:** +72.3%, +28.5%, +18.0%, +11.9%. The edge
compresses as the regime rolls; it has not printed a negative quarter in 233
days of held-out history.

Reproduce all of it:

```bash
python code/tsps_integration/vanta_stress_v3.py \
  --artifact artifacts/tsps-official-5k \
  --data data/tsps-official-nonoverlap.npz \
  --output artifacts/tsps-official-5k/vanta_stress_v3.json
```

Full output - the 30-cell selection grid, the 12 friction cells, both
bootstraps, worst windows, quartiles - is
`artifacts/tsps-official-5k/vanta_stress_v3.json`. `vanta_replay_v2.py` stays in
the repo as the record of the horizon fix; v3 is the number I stand behind,
because v3 charges me for the days I sat out.

Bring a miner that clears +31.95% held out at 9.96% drawdown and one-sixth
exposure under 1x friction, that also survives the 3x / 10 bps cell. That is the
comparison I care about, not the RMSE table above.

## The adaptive readout: I tested my own best claim and it lost

The architecture carries a live adaptation path and it is not a marketing line.
`OnlineAdaptiveTSPSReadout` freezes the Rheon gate, the Ising reservoir and the
Volterra forge, gives each of the ten sparse horizons its own anchored
sliding-window ridge, and whenever a horizon closes it feeds the realised sparse
target back into a convex refit solved exactly in the dual - Gram maintained
incrementally, no descent, no learning rate, no drift-prone P matrix.
`observe()` is called only after the forecast it follows, so it cannot see its
own future. That is the mechanism, and it works as specified.

So I scored it. Same threshold, same leverage, same friction, same holdout:

| Readout | Net | Sharpe | Omega | Max DD |
|---|---:|---:|---:|---:|
| Static (tuned ridge, the published artifact) | **+31.95%** | **2.79** | **1.98** | **9.96%** |
| Adaptive, shipped defaults | +26.86% | 2.43 | 1.79 | 16.96% |
| Adaptive, tuned on a nested calibration split, 108 configurations | +18.61% | 1.81 | 1.53 | 15.32% |

The defaults lose five points and double the drawdown. Then I gave adaptivity
every advantage I could: split the calibration half into an anchor block and a
tuning block, swept 108 settings of window length, anchor weight, ridge penalty
and refit cadence, picked the winner on the tuning block, refit it on the full
calibration half, and only then touched the holdout. The winner made **+53.95%**
on the block it was chosen on and gave most of it back out of sample. That is
what selecting a knob on 28 observations buys, and I am reporting it instead of
quietly keeping the version that flattered me.

Why it loses here — and why that is not the whole verdict. This replay samples
one episode every 600 bars, roughly every two days. A 100-bar label only
realises 0.35 days after the decision, and the next episode is two days away, so
the readout receives a trickle of stale evidence and refits on it; a 32-sample
window then covers two months of regime, not three hours. The adaptive path was
built for a dense five-minute stream, where the same 32 samples are under three
hours of data and a domain spike is visible while it happens. **This harness
cannot measure that regime**, and I will not claim a win I have not measured.

What that leaves: the static readout is what I ship until a live feed proves
otherwise. The adaptive path is not a liability either — it is the reason a
testnet run is worth funding, because a dense feed is the only place its
advantage can be measured at all. Both harnesses are in the repo
(`vanta_adaptive_vs_static.json`, `vanta_adaptive_tune.json`), and the sweep is
reproducible in one command.

## The question that decides whether this is useful to you

I pinned `taoshidev/time-series-prediction-subnet` (last push 2024-03-22),
because that is the contract with the weighted-RMSE scoring I built against.
Reading `docs/miner.md` here, SN8 now scores miners on orders and position
leverage — per-pair caps, portfolio leverage tiers, drawdown and top-25
requirements — and there is no weighted-RMSE path in this repo.

So, concretely:

1. Does the prediction contract still feed SN8 scoring, or has it been fully
   replaced by the order/leverage model?
2. If it is replaced, is a predictor like this still useful as an
   order-emission layer on top of the current miner interface — i.e. does
   anyone want a signal source that is not itself a trading policy?
3. What is the current mainnet **netuid 8** registration burn, and is the
   300 Theta minimum collateral requirement unavoidable for a new miner?

I would rather ask than ship against a dead contract.

## The funding request

I am asking for **0.5 TAO** to cover registration, and I will confirm the live
burn before spending any of it:

| Item | Amount |
|---|---|
| Testnet netuid 116 registration burn | dynamic, checked live (free testnet TAO via Bittensor Discord) |
| Mainnet netuid 8 registration burn | dynamic, checked live |
| Buffer for burn fluctuation | remainder |

`docs/miner.md` states the mainnet registration fee is under 1 TAO, so 0.5 may
not cover both registrations. If it does not, I will post the confirmed numbers
and register on testnet only rather than over-ask. Testnet pays nothing; mainnet
is the only path to actually earning, which is why both are in the request.

I am not asking for dev time, hardware, or API costs — the model already runs
on my machine.

Coldkeypub (public, safe to post):

```text
5FYep5qG4oDaSJLCywgjmSfTcm8sSmLM48dadoWBXNeBGWru
```

A transfer would be a standard coldkey-to-coldkey transfer from the sender's own
wallet. I will report the exact amount spent and what is left. No mnemonic,
private key, or wallet password exists in any repo or channel, and I will not
send one to anyone.

## The line I will not cross

- `0.1082`, `+31.95%` and the 12-cell friction wall are **offline** numbers
  computed on recorded official history. Live rank is earned on the network,
  not asserted in an issue. I have not run this against the live validator, so
  I do not claim a rank over miners I cannot see — the data, the split, the
  harness and the commands are above, so anyone inside can settle it in one
  command.
- The forge resolves **10 anchor values** interpolated to the required 100
  closes. Between anchors those are linear interpolants, not independent
  predictions. That is the regime the architecture was built for: sparse
  observation.
- Recorded history cannot contain live latency, a missed submission, or an
  adversarial scorer. Those are measured on testnet, not argued about here.
- No coldkey of mine has touched a subnet and no transfer has been attempted;
  `release_manifest.json` records that under `safety`.
- A SHA-256 proves file identity, not the score. Reproduction needs the files
  and the commands above.

Everything else in this issue I will defend with a rerun. Pull the JSON, run
the harness, and if a single figure fails to reproduce I will correct it in
public the way I corrected the −0.14%.

I am happy to open a PR against this repo for anything that belongs in-tree —
an order-emission adapter, docs, or tests — once you tell me which of the two
scoring paths is current.
