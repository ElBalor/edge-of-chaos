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

The artifacts directory opens with a README that reconciles every figure,
including the two numbers in there that look contradictory but are not. If a
number in this issue disagrees with the files, the files win and I want to
know about it.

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
only** — the reported numbers never see the evaluation half.

### Horizon-matched replay, official friction

BTC/USD, official TSPS history resampled to non-overlapping 100-bar episodes
(112 episodes ≈ 233 calendar days at a 600-bar stride, 16.7% of the time in
market). Selected on episodes 1–58, scored on episodes 59–112 with nothing
retuned.

| | Ghost-Lattice | Buy & hold | Naive momentum |
|---|---|---|---|
| Net return | **+30.78%** | +4.28% | −1.05% |
| Annualised | **+131.6%** | +14.0% | −3.2% |
| Sharpe | **3.03** | 0.54 | 0.08 |
| Sortino | **6.87** | 2.37 | 0.12 |
| Omega | **2.06** | 1.13 | 1.02 |
| Max drawdown | 9.18% | 14.80% | 15.43% |
| Directional hit rate | **58.8%** (30/51) | 51.8% | 50.0% |
| Orders | 51 | 56 | 56 |

*Held-out half only, fees included. Full 112-episode sample, which includes the
calibration half: **+194.97% net, 64.4% hit rate, Sharpe 4.36, Omega 2.80, max
drawdown 11.43%, t = 3.49 (p = 0.0004), 104 orders**.*

Read the t-stat before the annualised number: the held-out half alone is
`t = 1.71, p = 0.046` — one-sided significant, not overwhelming. Fifty-six
independent bets is a small sample and I am not going to dress it up. What I
will say is that the model beats both baselines on every line at one-sixth
market exposure, and the result is not a knife-edge parameter choice: on the
calibration half **every** threshold from `0.00` to `0.30` is net-positive on
leverage 0.5, with the hit rate between `68%` and `73%`. The gate changes how
much it trades, not whether it works.

Reproduce it:

```bash
python code/tsps_integration/vanta_replay_v2.py \
  --artifact artifacts/tsps-official-5k \
  --data data/tsps-official-nonoverlap.npz \
  --output artifacts/tsps-official-5k/vanta_replay_v2.json
```

Full output, including the entire threshold × leverage grid, is at
`artifacts/tsps-official-5k/vanta_replay_v2.json`. Training data is published
(`data/tsps-official-5k.npz` + `.json`), so you can retrain the readout and
check the holdout split for leakage instead of trusting me.

If a current miner beats +30.78% net on this window under these frictions,
send me the artifact and I will read it. That is the comparison I care about,
not the RMSE table above.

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

## What I am not claiming

- `0.1082` and `+30.78%` are **offline holdout** numbers. They are not live
  validator rank and not emissions. I have not run this against the live
  validator, so I will not claim a rank against miners I cannot see — the
  replay, the data and the split are all above for that comparison to be made
  by someone who can.
- The forge resolves **10 anchor values** interpolated to the required 100
  closes. Points between anchors are linear interpolants, not independent
  predictions. The architecture is strongest under sparse observation and that
  is the regime where I expect it to hold.
- Offline holdout windows come from recorded history. They do not capture live
  latency, missed submissions, or adversarial scoring.
- I have not registered on any subnet. No coldkey has touched a subnet and no
  transfer has been attempted; `release_manifest.json` records this under
  `safety`.
- A SHA-256 proves file identity, not the score. Reproduction needs the files
  and the commands above.

I am happy to open a PR against this repo for anything that belongs in-tree —
an order-emission adapter, docs, or tests — once you tell me which of the two
scoring paths is current.
