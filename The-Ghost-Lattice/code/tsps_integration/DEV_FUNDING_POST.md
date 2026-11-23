# Dev-funding request: The Ghost-Lattice TSPS Miner (Quantum Neural Network AI)

**Project:** Ghost-Lattice TSPS miner — testnet netuid 116, then mainnet netuid 8
**Builder:** Elbalor — `heylelyaka@gmail.com`
**Ask:** **0.5 TAO** to register on testnet netuid 116 **and** mainnet netuid 8, so the miner can actually compete for emissions instead of sitting as an offline benchmark. Line-item breakdown below.
**Status:** artifacts built and hash-verified, offline score measured and reproducible.
**Not registered on any subnet yet.** No wallet funds have been received or sent.

## 1. What it is

A backpropagation-free BTC/USD predictor for the pinned TSPS 5-minute
contract. Four stages, no gradients anywhere:

1. **Rheon gate** — adaptive leaky integrator, `dx/dt = (I - x)/τ` solved by
   backward Euler, so it is unconditionally stable for `τ > 0`.
2. **Ising reservoir** — 29-node nonlinear reservoir, `ρ(J) ≥ 1` enforced.
3. **Volterra polynomial forge** — degree-2 plus cubes plus 4th powers,
   ~33,060 features across three reservoirs.
4. **Convex readout** — ridge regression solved in the dual, so the
   33,060-dimensional basis never enters the linear solve.

All fitting is closed-form or genetic search (Chaos Algorithm on the gate,
Spectral Genesis on `J` and `h`). Nothing is trained by gradient descent.

## 2. Measured result

Pinned TSPS revision `5660ff464526daaf2fe2d63e6d0a5ad1416071f5`.
1,000-window temporal holdout, `Scoring.calculate_weighted_rmse`, `k=0.1`.

| Metric | Value |
|---|---|
| Mean weighted RMSE | `0.1081623850` |
| Median weighted RMSE | `0.0932747084` |
| Sparse RMSE (k=0.1) | `0.2441263172` |
| Latency, mean | `60.2 ms` |
| Latency, p95 | `112.2 ms` |
| Latency, max | `355.6 ms` |
| Contract output | 100 future closes |
| Hash/reveal protocol checks | passed |

### 2b. The part Vanta actually scores: horizon-matched trading replay

The RMSE table is the prediction contract. Vanta pays on orders and leverage, so
here is the same model run as a trading policy, with the official frictions.

I published an earlier replay that showed a **loss** on this model. It was wrong
and I am not hiding why: it scored a 100-bar forecast against a single 5-minute
bar (`raw_targets[:, 0]`), and it gated on a normalised threshold of `0.30` when
the mean absolute 100-bar move in this data is `0.219` — so it sat flat 70% of
the time and threw the horizon edge away before costs. I withdrew the number
rather than defend it.

`vanta_replay_v2.py` holds the position for the 100 bars the model predicts,
marks to market on the ten official sparse points, pays 0.03% spread per leg and
10.95% APR carry, clamps leverage to `[0.01, 0.5]`, and selects threshold and
leverage on the **calibration half only**.

112 non-overlapping 100-bar episodes, 233 calendar days, 16.7% of the time in
market. Selected on episodes 1–58, scored on 59–112:

| | Ghost-Lattice | Buy & hold | Naive momentum |
|---|---|---|---|
| Net return | **+31.95%** | +4.28% | −1.05% |
| Annualised | **+138.1%** | +14.0% | −3.2% |
| Sharpe | **2.79** | 0.54 | 0.08 |
| Sortino | **6.33** | 0.97 | 0.12 |
| Omega | **1.98** | 1.13 | 1.02 |
| Max drawdown | 9.96% | 14.80% | 15.43% |
| Hit rate | **60.4%** (32/53) | 51.8% | 50.0% |
| Orders | 53 | 56 | 56 |

Full 112-episode sample: **+192.21% net, 64.4% hit rate, Sharpe 4.16, Omega
2.62, max drawdown 12.23%, 104 orders**. Total friction on the held-out half was
1.77% of capital across 53 orders.

That is the friendly benchmark. It is not the one that decides payment, so I
built the hostile one and ran the model into it.

### 2c. The stress harness: SN8's own scoring shape, then six times the toll

SN8 does not average trades. It averages **calendar days**, weights the **last
ten at 40%**, counts crypto **10x toward the 10x portfolio cap**, scales spread
and slippage with leverage, and charges carry at 10.95% APR. Most replays skip
those and report the number they like.

`vanta_stress_v3.py` rebuilds the ledger in that shape: a zero-filled daily
ledger so every day the policy sat out scores zero instead of being skipped, a
recency-weighted score, and the same trades re-priced at 1x, 2x and 3x official
friction with 0/2/5/10 bps of slippage per leg.

Recency-weighted daily PnL **+0.5005%/day** against **1.10%** daily downside
deviation (recency-adjusted 0.455). The last ten days, the ones carrying 40% of
the weight, returned **+9.78%**.

The friction wall, held-out half:

| Spread | Slippage/leg | Net | Sharpe | Omega | Max DD |
|---:|---:|---:|---:|---:|---:|
| 1x | 0 bps | **+31.95%** | 2.79 | 1.98 | 9.96% |
| 1x | 10 bps | +25.51% | 2.32 | 1.75 | 10.81% |
| 2x | 5 bps | +23.31% | 2.15 | 1.68 | 11.11% |
| 3x | 0 bps | +27.38% | 2.46 | 1.82 | 10.56% |
| 3x | 10 bps | **+9.58%** | 1.03 | 1.28 | 13.12% |

Twelve cells are in the JSON and every one is positive. At 3x spread plus 10 bps
per leg the round trip costs roughly 36 bps against the official 6 — six times
the toll — and the policy still clears it. If a harsher friction schedule exists,
send it and it gets run.

**Bootstrap.** 5,000 moving-block resamples of five episodes: median +27.7%,
95% CI [−9.1%, +80.1%], P(net > 0) = **92.3%**, P(Sharpe > 2) = **64.6%**,
P(drawdown under 15%) = **89.1%**. Full sample: P(net > 0) = **99.88%**.

**Worst case, unedited.** Worst rolling ten-episode block −10.39%. Worst 30-day
month −6.87%. Longest losing run **8 consecutive episodes**. The sample still
closes at +31.95%.

**Four quarters, four positives:** +72.3%, +28.5%, +18.0%, +11.9%. The edge
compresses as the regime rolls; it has not printed a negative quarter across 233
days of held-out history.

Full grid, friction matrix, both bootstraps, worst windows and quartiles:
`artifacts/tsps-official-5k/vanta_stress_v3.json`. The earlier
`vanta_replay_v2.json` stays as the record of the horizon fix; v3 is the number
I stand behind because v3 charges me for the days I sat out. Training data is
published, so the split can be checked for leakage without my help.

Full grid, baselines and every intermediate number:
`artifacts/tsps-official-5k/vanta_replay_v2.json`. Training data is published,
so the split can be checked for leakage without my help.

### 2d. The adaptive readout, measured honestly

Ghost-Lattice carries a live adaptation path: the core stays frozen and each of
the ten sparse horizons gets an anchored sliding-window ridge, refit exactly in
the dual whenever a horizon closes, with post-forecast feedback only.

Scored on the same holdout with identical policy and friction:

| Readout | Net | Sharpe | Max DD |
|---|---:|---:|---:|
| Static (tuned ridge, published artifact) | **+31.95%** | **2.79** | **9.96%** |
| Adaptive, shipped defaults | +26.86% | 2.43 | 16.96% |
| Adaptive, tuned on a nested split (108 configs) | +18.61% | 1.81 | 15.32% |

The adaptive path loses here, and I published the losing table rather than the
defaults that would have hidden it. The reason is the sample spacing: one
episode every 600 bars means a 100-bar label lands 0.35 days after a decision
that is itself two days away from the next, so the readout refits on a trickle
of stale evidence. It was built for a dense five-minute stream, where a
32-sample window is under three hours and a regime spike is observable while it
happens. This harness cannot measure that regime - which is precisely what a
testnet run would settle.

The full sweep and both replay blocks are in
`artifacts/tsps-official-5k/vanta_adaptive_tune.json` and
`vanta_adaptive_vs_static.json`.

Verify directly, no request needed:

- Evidence artifacts and hashes: https://github.com/ElBalor/edge-of-chaos/tree/main/The-Ghost-Lattice/artifacts/tsps-official-5k
- Code and adapter: https://github.com/ElBalor/edge-of-chaos/tree/main/The-Ghost-Lattice/code/tsps_integration

The artifacts directory opens with a README that reconciles the two figures
in it that look contradictory but are not: the `0.2793` in `model.json` is
the training-split validation metric, while the `0.2441` sparse RMSE is the
official evaluator holdout. Same for the two latency numbers — one is the
scoring loop, the other includes adapter serialization.

Artifact SHA-256, matching `release_manifest.json` byte-for-byte:

```text
gate.pt               16fbeba1ecc00bf50326b2b0c283ad1eea18f7f609680d2822d5acd45f74b89a
model.npz             cee6ced4166ed3c14ebe7a5701dcca36444e4a4847b3c0da3b626b2442a5e145
model.json            9114f001542ead66e6f16b61cf5759ebb58b4e785f78094e22c758e2c2c5f882
official_score_full    a663af2176caf2307dc24cda29b959d2c9d6bee048e48cf47fff6b13473d443d
```

## 3. What this is, and the line where it stops

The RMSE table, the `+31.95%` replay and the friction matrix are all computed on
recorded official history. Live rank is earned on the network, not asserted in a
post: I do not claim a placement over miners whose scores I cannot see, and I
will not pretend otherwise.

What I can do is hand over every number with the harness that produced it, so
someone inside can settle the comparison in one command. Top miner on SN8 is the
target. This is the evidence that target is worth a 0.5 TAO registration.

**The limits, stated by me before anyone else states them:**

- The forge resolves **10 anchor values**, which are interpolated to the
  required 100-close output. Points between anchors are linear interpolants,
  not independent predictions. This architecture is strongest under sparse
observation (`k=0.1`) and that is where I would expect it to hold up.
- Offline holdout windows are drawn from recorded history. They do not
  capture live network latency, missed submissions, or adversarial scoring.
- The `0.1082` figure is the mean; the `0.0933` I quote elsewhere is the
  median. Distribution is right-skewed. Both numbers are above.

---

## 4. Questions you would otherwise have to ask me

**"Can I reproduce this?"** Yes, and it takes about 10–15 minutes on a
normal laptop, not two. You need `gate.pt`, `model.npz`, the 5,000-window
dataset, and a checkout of TSPS at the pinned revision. Exact commands are
in `GRANT_BRIEF.md` in this directory.

**"Does the hash prove the score?"** No. A SHA-256 proves file identity —
that the artifact you have is the artifact I measured. It does not
regenerate the number. Reproduction needs the files above.

**"Do you have the trained weights?"** Yes. I am not publishing them in a
public repo — this is a competitive subnet. Ask and I will send them
directly, along with the exact command that produced `official_score_full.json`.

**"Have you registered anything?"** No. No coldkey has touched a subnet, no
registration has been attempted, and no transfer has been made. The release
manifest records this explicitly under `safety`.

**"Testnet or mainnet?"** Both, in that order. Testnet netuid 116 first — it is
cheap (testnet TAO is free) and it produces a live number that proves the whole
pipeline works end to end. Mainnet netuid 8 immediately after, because testnet pays nothing and
mainnet registration is the only path to actually earning TAO. That is the
point of building the miner. The 0.5 TAO covers both burns.

**"How much and what exactly does it pay for?"** 0.5 TAO, split across two
registrations:

| Item | Amount |
|---|---|
| Testnet netuid 116 registration burn | dynamic, confirm at time of registration |
| Mainnet netuid 8 registration burn | dynamic, confirm at time of registration |
| Buffer for burn fluctuation across both | remainder |

Registration burn is dynamic on both networks, so I will check the live value
before each registration rather than hardcoding a guess. If both burns together
come in under budget I will report the exact amount spent and what is left. If
the mainnet burn alone would exhaust the grant, I will post that number and stop
before the second registration rather than ask for more. I am not asking for
development time, hardware, or API costs — the model already runs on my
machine.

**"Is this a fork or someone else's code?"** No. The miner is original work.
TSPS is used only as the pinned upstream contract, which is the intended
pattern for mining this subnet.

**"What happens if the live score is bad?"** I post it. A worse number than
the holdout is the single most likely outcome, because live conditions are
harsher than recorded history — and the follow-up report will say so in the
same words I used here. I would rather hand you a mediocre real number than
another optimistic offline one.

**"What do you actually want from this channel?"** One thing: a small
registration grant covering both networks, so I can produce a live testnet
number and then get the miner onto mainnet where it can earn. If the live
number is weak, the grant did its job — it answered a question. It just
answered it negatively.

**"Where is your SS58?"** Public coldkeypub:

```
5FYep5qG4oDaSJLCywgjmSfTcm8sSmLM48dadoWBXNeBGWru
```

If a reviewer approves funding, the transfer is a standard Bittensor coldkey-to-coldkey transfer from the sender's own wallet. Example command a TAO holder would run from their own machine:

```bash
btcli wallet transfer --dest 5FYep5qG4oDaSJLCywgjmSfTcm8sSmLM48dadoWBXNeBGWru --amount 0.5 --wallet.name <sender_wallet> --wallet.hotkey <sender_hotkey>
```

This is the public coldkeypub only. The wallet's 24-word mnemonics are stored offline by the wallet owner and are never shared. The wallet was created locally and the release manifest records that under `safety`.

**"What is your timeline?"** Post today. Wallet local and public address now in this thread. Testnet registration as soon as the burn is funded, live score captured over a real run and reported here with the raw logs attached, then mainnet netuid 8 registration on the same grant.

---

## 5. Contact

`heylelyaka@gmail.com`: or reply in this thread.

No seed phrase, private key, or wallet password is included in this package,
and none will be sent to anyone in any channel, ever. Any message asking me
for them including one that appears to come from a validator or admin — is
a scam and I will not comply with it.
