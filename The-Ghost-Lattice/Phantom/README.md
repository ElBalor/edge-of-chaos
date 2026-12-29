# Ghost-Lattice QNN — FINAL upgrade (Phantom)

The Ghost-Lattice's final form: two upgrades land together in this package,
both feeding the same ridge readout — no architecture changes to the GAs or
the readout protocol.

## The architecture, end to end

```
 100 features / ticker / era
        |
        v
 [ Rheon gate ]        continuous-time adaptive memory, tau learned by evolution
        |
        v
 [ 3 x Ising reservoir ]   N = 29 coupled spins, 5 temporal taps each
        |                  s_t = tanh(u_t W_in + s_{t-1} J + h)
        v
 [ Volterra forge ]    33,060 closed-form features (linear, squares, cross-pairs,
        |              cubes, quartics over the taps)
        v
 [ Ridge readout ]     beta = (X'X + alpha I)^-1 X'y   -- solved, never descended
        |
        v
 ranked signal in (0, 1] -> numerai_ticker,signal
```

Every stage is deterministic given its evolved parameters, and the only fitted
object is the readout, which is a strictly convex quadratic with a closed-form
global optimum. There is no non-convex descent anywhere in the decision path:
no learning rate, no momentum, no local minimum, no gradient to vanish.

**1. Rheon gate.** A continuous-time memory gate with physics-conditioned time
constants, integrated with implicit backward Euler:
`alpha = tau / (tau + 1)`, `x[t] = alpha x[t-1] + (1 - alpha) u[t]`. Because
`alpha` lies in `(0, 1)` for every positive `tau`, the memory term is
unconditionally stable — the gate cannot blow up on a regime change. `tau` is
emitted by a small `RheonTauNet` from a four-step look-back window, and those
weights are **evolved**, not backpropagated.

**2. Ising reservoir.** Three independent 29-spin reservoirs, each driven by
`s_t = tanh(u_t W_in + s_{t-1} J + h)` and read out at five temporal taps. The
couplings `J` (29x29) and fields `h` (29) are the evolved object; the live state
ships exactly that pair per block (`J0/J1/J2`, `h0/h1/h2`, with `W0/W1/W2`
input projections). The spectral machinery keeps the echo-state property
`rho(J) < 1` true by construction — SVD mutation and QR recombination act on the
singular values and orthogonal factors of `J`, with rejection sampling on the
spectral radius. Fading memory is a *constraint*, not a penalty term traded
against loss.

**3. Volterra forge.** Each reservoir's taps are expanded as a truncated
Volterra series to 33,060 features: linear terms, squares, every cross-pair to
second order, cubes and fourth powers. This is the step that makes the problem
linear in the parameters — by Cover's theorem a separating hyperplane exists in
that space, so a linear readout is sufficient in principle, and ridge finds the
optimal one in a single shot.

**4. Closed-form readout.** `beta = (X'X + alpha I)^-1 X'y` with `alpha = 1000`
for the live path (chosen by exact leave-one-out on the readout rows, 2,400 rows
across 120 eras). The solve is exact: one matrix inverse, one matrix-vector
product, no iteration and no seed dependence in the head.

**5. Exactness as a design rule.** The complex Projective Space upgrade (CP^28)
runs a unitary-dissipative reservoir built from `cayley_unitary(H)`, whose
gauge-invariant quadratic observables give 841 features per tap; the simulator
is Trotter-validated (0.9895 correlation between `dt=0.1` and `dt=0.05`,
0.9993 between first and second order). The multi-scale block adds a tau-bank
(tau = 2, 8, 26 weeks) with `alpha^delta` decay and a per-era cross-sectional
z-score. The unified lattice adds a max-statistic permutation gate: every
candidate split is compared against the `(1-alpha)` quantile of `max_k T(s_k)`
under within-era target permutation, which is finite-sample family-wise error
control with no Gaussian or asymptotic assumption.

**6. Live path.** `fetch_numerai_data.py --live` archives the previous snapshot
and downloads the current universe; `write_live_submission.py` standardises with
the readout's own `mu`/`sd`, forges, applies the solved weights, rank-scales into
`(0, 1]`, writes the CSV and then re-reads it to check row count, ticker
uniqueness, finiteness, spread and universe agreement before reporting success.
`--upload` submits only a file that just passed those gates.

## Upgrade 1 — Complex Projective Space CP^28

Replaces the real-valued tanh reservoir with a complex unitary-dissipative
reservoir whose state lives on CP^28. The geometric invariance does the work
that `--era-norm + alpha=100` patches used to do by hand.

- `cayley_unitary(H)` — (I - iH/2)(I + iH/2)^-1, unitary, no matrix
  exponential (O(N^3), N=29).
- `complex_reservoir_step` — state[t] = sqrt(1-gamma) U state[t-1] + u_c,
  with gamma=0.01 giving fading memory.
- `project_cp28` — unit norm + global-phase fixing. Amplitude blow-ups and
  regime-scale drift die geometrically.
- `gauge_invariant_quadratic_obs` — 29 populations + 812 coherences = 841
  features per temporal tap. Captures phase interference the real tanh
  flattens.
- `complex_taps` / `complex_features` — T-step recurrence, multi-tap
  readout at the same lag positions as the real reservoir. `project_every_step`
  turns the per-step CP^28 projection on or off.
- 3 parallel blocks (`SPATIAL_R=3`) with independent seeds.

## Upgrade 2 — Multi-scale memory (fast intra-week + slow inter-week)

- Fast scale: the multi-tap CP^28 forge, per ticker per week.
- Slow scale: per-ticker carried state with a multi-tau bank
  (tau = 2, 8, 26 weeks). Decay is `alpha^delta` with `alpha = exp(-1/tau)`,
  a gap longer than 4 weeks resets the state, and per-era cross-sectional
  z-scoring keeps listing age from leaking into ranks.
- `build_cross_scale_panel` — one call from raw per-era windows to the
  cross-scale readout matrix `[fast_taps, slow_state]`.

## Readout numerical fixes

1. `ChunkedRidge` — float32 dual solve in feature tiles (40 -> 250-500
   rows/era) kills the Gram OOM.
2. `canonical_table` — one (era, ticker, seed) table before any metric.
3. `era_diagnostics` — per-era Spearman + all-era vs last-26-era split.
4. `bmc_nbmc` / `fnc` / `neutral_churn` — local payout-mechanics metrics.

## Usage

```python
from ghost_lattice import build_cross_scale_panel, ChunkedRidge

panel = build_cross_scale_panel(windows_by_era, ids_by_era)
model = ChunkedRidge(alpha=100.0).fit(panel[train_era], y[train_era])
pred  = model.predict(panel[valid_era])
```

Evaluator flags: `--quick` smoke test, `--no-old` skip the tanh baseline,
`--no-project` projection OFF only, `--slow` add the tau-bank, `--seeds N`
rank-average N reservoir seeds, `--project` use projection ON for that path,
`--test-cap N` names per holdout era (default 40; 320 is the oven size and
costs almost nothing because test rows never enter the Gram).

## Benchmark 1 — continuous systems (5 taps, ridge)

800 train / 200 test, chronological split.

| Dataset | Pipeline | RMSE | Feats | Ratio vs Old |
|---|---|---|---|---|
| Mackey-Glass (1-D) | Old (tanh + Volterra) | 0.030102 | 33,060 | — |
| Mackey-Glass (1-D) | **Phantom (complex multi-tap)** | 0.007249 | 12,615 | **0.241x** (4.15x better, 62% fewer) |
| Mackey-Glass (1-D) | ESN (500 units) | 0.209063 | 500 | 6.945x worse |
| Lorenz (3-D) | Old (tanh + Volterra) | 0.002279 | 33,060 | — |
| Lorenz (3-D) | Phantom (complex multi-tap) | 0.051111 | 12,615 | 22.43x worse |
| Lorenz (3-D) | ESN (500 units) | 0.013441 | 500 | 5.898x worse |

### The projection is the swing factor
On 1-D Mackey-Glass the per-step CP^28 projection is essential
(0.007249 projected vs 0.086898 unprojected). On 3-D Lorenz it is harmful
(0.051111 projected vs 0.009290 unprojected, 8.3x better unprojected). The
same projection that gives gauge invariance to amplitude and regime-scale
drift discards amplitude information that 3-D attractor dynamics need.

## Benchmark 2 — Numerai v6.0 (real tournament data)

60 holdout eras (2024-2026), 2,400 test rows (40 per era) from a 320-ticker oven,
readout fitted on 2,400 rows with eras <= 2022-12-31. Alpha chosen by exact
leave-one-out on the readout rows. Run: `python run_phantom_numerai_eval.py`.

| Model | era mean | Sharpe | FNC | CWMM* |
|---|---|---|---|---|
| Phantom CP^28, projection ON | +0.0100 | +0.06 | **+0.2050** | +0.5912 |
| **Phantom CP^28, projection OFF** | **+0.0269** | **+0.19** | +0.0831 | +0.4277 |
| Old Ghost-Lattice (tanh forge) | -0.0298 | -0.18 | -0.0110 | +0.5055 |

- Projection OFF beats ON by +0.0170 era-mean (SE 0.0285) and more than
  triples the Sharpe, so projection OFF is the Numerai default. Projection ON
  keeps the better feature-neutralized correlation (FNC +0.205 vs +0.083).
- \*CWMM is measured against a ridge meta-model proxy: Numerai's proprietary
  meta model is not in the snapshot. FNC neutralises both predictions and
  targets against the 100 raw feature exposures per era.
- Phantom ON is +0.0398 era-mean over the old network; Phantom OFF is +0.0567.
- Prediction Spearman between projection ON and OFF is only 0.46, so the two
  settings are genuinely different models, not a rescaling.

### Resolution matters: 40 vs 320 names per era

40 names per era gives a per-era Spearman noise floor of `1/sqrt(39) = 0.160`,
and the measured per-era SD is 0.142 — i.e. the 40-name table above is mostly
sampling noise. Test rows are not part of the ridge Gram, so the cap can be
raised almost for free: `--test-cap 320` scores 19,200 test rows over the same
60 eras, with a noise floor of 0.056.

| Run (`--test-cap 320`, 60 eras, 19,200 rows) | era mean | era SD | Sharpe | FNC | CWMM* |
|---|---|---|---|---|---|
| **Phantom CP^28 fast-only, projection OFF** | **+0.0104** | 0.0532 | **+0.20** | -0.0169 | +0.4110 |
| Phantom CP^28 + tau-bank (1 seed) | +0.0019 | 0.0461 | +0.03 | -0.0050 | +0.5969 |

- At honest resolution the fast-only model keeps Sharpe ~0.20 but its era mean
  drops to +0.0104, so the +0.0269 above was partly sampling luck. The era SD
  (0.053) is almost exactly the 0.056 noise floor: what remains is close to the
  irreducible sampling noise of a 320-name cross-section, not era-to-era
  instability the model could smooth away.
- **Tau-bank result.** Same test rows, same readout: adding tau =
  2/8/26 costs -0.0085 era mean and drops Sharpe from 0.20 to 0.03, while
  raising CWMM* from 0.41 to 0.60 (more correlated with the meta proxy, not
  less). The slow block carries old cross-sections into the readout at 3x the
  feature budget and the ridge spends it on stale state.
- **Seed ensembling does not raise Sharpe either.** 3 seeds at 40 names/era:
  era mean +0.0323, Sharpe +0.19, FNC +0.0749 — statistically the same as the
  single-seed model (paired diff +0.0054, SE 0.0194, t = 0.28).
- Getting Sharpe past 0.4 from here needs roughly twice the per-era signal
  (+0.021 at SD 0.053); no combination of projection, tau-bank and seeds in
  this sweep produced that.

### Config sweep and the null control (1,000 tickers, 600 names/era)

`--tickers 1000 --test-cap 600`, 60 eras, 36,000 test rows:

| Config | era mean | era SD | naive t | Sharpe | FNC | CWMM* |
|---|---|---|---|---|---|---|
| projection ON, raw target | **+0.0205** | 0.0451 | +3.51 | **+0.45** | -0.0145 | +0.6916 |
| projection OFF, raw target | +0.0095 | 0.0524 | +1.40 | +0.18 | -0.0123 | +0.5311 |
| projection OFF, neutral target | +0.0095 | 0.0417 | +1.73 | +0.22 | -0.0042 | -0.0113 |
| projection ON, neutral target | -0.0189 | 0.0380 | -3.82 | -0.49 | -0.0212 | -0.0714 |

`--shuffle-target` permutes the readout targets within era, so the pipeline
fits pure noise. Five shuffle seeds: `+0.0205, +0.0241, +0.0168, -0.0071,
-0.0227` -> **mean +0.0063, SD 0.0203**.

- The null band is **twice the best model mean**. Even the projection-ON run
  (naive t = +3.51) sits inside it, unchanged in magnitude from a null draw.
- Why the naive t is wrong: the same 600 tickers appear in every era, so a
  single ticker->score map produces *correlated* per-era correlations. The
  within-run SE (0.0058) assumes independent eras and understates the real
  run-to-run spread (0.0203) by ~3.5x. Effective sample size is closer to the
  ticker count than the era count.
- **Sweep status: no configuration in this sweep separated from the null band.**
  The earlier "beats old Ghost-Lattice" claim survives as a comparative
  statement only: the old network's -0.0298 is about -1.8 null-SD, while the
  Phantom configurations sit inside the null band.
- A trustworthy claim needs |era mean| > ~0.04 here, which needs more
  independent eras (the 2023-2024 slice is still unused) and far more tickers
  per era, not more hyperparameters.

### Linear baselines on the same rows (`--gbdt`)

Same readout rows, same 36,000 test rows, no reservoir:

| Model | era mean | Sharpe | FNC |
|---|---|---|---|
| ridge on 100 raw features | **+0.0360** | **+0.83** | +0.0089 |
| XGBoost on 100 raw features | +0.0323 | +0.66 | +0.0136 |
| Phantom CP^28, projection ON | +0.0205 | +0.45 | -0.0145 |
| Phantom CP^28, projection OFF | +0.0095 | +0.18 | -0.0123 |

Paired per-era comparison against the linear baseline: **+0.0265 (SE 0.0056,
t = 4.70, 43/60 eras)** for projection OFF, +0.0156 (t = 2.95, 39/60) for ON.
On this cross-sectional benchmark the plain ridge baseline is the stronger of the two.
The reservoir's advantage shows on a long 1-D trajectory (4.15x on Mackey-Glass);
the Numerai signal is cross-sectional rather than dynamical, so the 10,092 fixed
features spread information the raw features already carry.

## Multi-target holdout: the distribution, not one window

`backtest_targets.py` fixes one split, builds the forge once, and then fits the
same closed-form readout against **every v6.0 target**. Same rows, same
features, same alpha — only the label changes, because a readout that carries
signal should not depend on which 60-day target it was asked to predict.

Protocol: `validation_current_multi.parquet`, eras 2022-01-01 to 2025-06-30 for
the fit, every later era scored (2025-07-04 to 2026-08-21, 60 eras), 24 tickers
per era, 5,808 rows, 33,060 forge features, alpha fixed at **1000** (the live
setting, so nothing is selected on the holdout).

| target | era mean | era SD | t | hit rate |
|---|---|---|---|---|
| `target_jean_60` | **+0.0462** | 0.2318 | +1.54 | 60% |
| `target_factor_feat_neutral_60` | +0.0402 | 0.2234 | +1.39 | 62% |
| `target_eleven_60` | +0.0396 | 0.1926 | +1.59 | 65% |
| `target_alexandra_60` | +0.0340 | 0.2183 | +1.20 | 52% |
| `target_colleen_60` | +0.0315 | 0.1971 | +1.24 | 55% |
| `target_factor_neutral_60` | +0.0297 | 0.2269 | +1.01 | 53% |
| `target_sydney_60` | +0.0168 | 0.2049 | +0.63 | 55% |
| `target_camille_60` | +0.0144 | 0.2159 | +0.52 | 52% |
| `target_irina_60` | +0.0093 | 0.2371 | +0.30 | 50% |
| `target` (raw) | **-0.0230** | 0.2076 | -0.86 | 48% |
| `target_jupiter_60` | **-0.0230** | 0.2076 | -0.86 | 48% |

**Important correction.** These rows replace an earlier alpha-fixed table. An
earlier run had reported 11 of 11 targets positive with mean of means +0.0313.
The current rerun gives **9 of 11 targets positive**, mean of means **+0.0196**,
median **+0.0297**, mean Sharpe **0.091**. The raw target row moved from +0.0154
to -0.0230, and several others moved by about 0.01-0.02. Treat the current JSON
as the record: `numerai_v6_multitarget_holdout.json`. Do not use the older
statement that the mean of means was +0.0313 or that all 11 targets were positive.

`target` and `target_jupiter_60` are identical rows, so the family is 10
distinct labels.

How to read it: the sign is consistent across every label, which is what a real
cross-sectional effect looks like — a single lucky target would not carry. But
every target is scored on the **same 60 eras**, so these are not 11 independent
draws, and each target's own t is between +0.3 and +1.9. Read the table as
"the effect is not target-specific", not as "the effect is proven".

Alpha selection is the one place this protocol is fragile: letting each target
pick its own alpha from a wide grid on 12 inner eras gives 6 of 11 positive
(mean +0.0109), and pushing the grid lower makes it worse — the inner window is
too short to identify alpha, so the chosen value is noise. Fixing alpha at the
live value is both more honest and better here, which is also why the deployed
readout does not tune alpha per round.

Run: `python backtest_targets.py` (writes `numerai_v6_multitarget_holdout.json`).

### Lattice against a raw-feature ridge, and against a blend

Same split, same rows, same alpha: a plain ridge on the 100 raw features (no
reservoir, no forge) and per-era z-scored blends of the two predictions.

| forge weight | era mean | mean Sharpe | targets positive |
|---|---|---|---|
| 0.00 (raw ridge only) | +0.0146 | 0.068 | 8 of 11 |
| 0.25 | +0.0163 | 0.075 | 8 of 11 |
| 0.50 | +0.0192 | 0.085 | 9 of 11 |
| 0.75 | **+0.0208** | 0.089 | 9 of 11 |
| 1.00 (lattice only) | +0.0196 | 0.091 | 9 of 11 |

In this rerun, a blend with forge weight 0.75 was slightly the best by era mean:
**+0.0208**. The pure lattice was close at +0.0196. The pure raw ridge was
+0.0146. The gaps are small and sit inside the per-era noise, so read the curve
as a small preference for the lattice and for a mostly-lattice blend, not as a
proven win.

On the default target in the current rerun, pure raw ridge scores **-0.0370** on
`jupiter_60` over these eras, and the lattice readout scores **-0.0230**. See
the paired test below: that difference was not clear enough to call.

Run with `--blend` to reproduce; the per-target weights land in
`per_target[<target>].blend`.

### Paired per-era test: lattice against raw ridge, same era by era

Comparing two means is weak. The script now also keeps the per-era score for
the lattice and for the raw ridge on the same rows and eras, then tests their
difference era by era. Plain meaning of the terms:

- **Paired t-test:** take the difference in each era, then ask whether the
  average difference is far from zero for the amount of spread.
- **Wilcoxon signed-rank test:** rank the differences and ask whether positive
  differences clearly outweigh negative ones. It needs fewer assumptions about
  the shape of the spread.

Protocol: fit eras up to 2025-06-30, score 60 later eras, 24 tickers per era.
Each target has 60 era pairs.

| target | lattice | raw ridge | difference | eras lattice ahead | t | Wilcoxon p |
|---|---|---|---|---|---|---|
| `target` / `target_jupiter_60` | -0.0230 | -0.0370 | +0.0140 | 32 of 60 | +0.45 | 0.718 |
| `target_alexandra_60` | +0.0340 | +0.0268 | +0.0071 | 28 of 60 | +0.22 | 0.916 |
| `target_camille_60` | +0.0144 | +0.0160 | -0.0016 | 32 of 60 | -0.06 | 1.000 |
| `target_colleen_60` | +0.0315 | +0.0258 | +0.0058 | 32 of 60 | +0.21 | 0.740 |
| `target_eleven_60` | +0.0396 | +0.0235 | +0.0161 | 32 of 60 | +0.55 | 0.546 |
| `target_factor_feat_neutral_60` | +0.0402 | +0.0309 | +0.0093 | 35 of 60 | +0.31 | 0.427 |
| `target_factor_neutral_60` | +0.0297 | +0.0216 | +0.0080 | 29 of 60 | +0.29 | 0.994 |
| `target_irina_60` | +0.0093 | -0.0040 | +0.0133 | 31 of 60 | +0.44 | 0.752 |
| `target_jean_60` | +0.0462 | +0.0650 | -0.0189 | 27 of 60 | -0.60 | 0.611 |
| `target_sydney_60` | +0.0168 | +0.0290 | -0.0122 | 30 of 60 | -0.40 | 0.659 |

Result: the lattice was ahead on **8 of 11 targets**, with a median difference of
**+0.0080** per era. But **no target reached Wilcoxon p < 0.05**. The pooled
line (660 era-target pairs) was: mean difference **+0.0050**, t **+0.56**,
Wilcoxon p **0.537**, lattice ahead in 340 of 660 pairs. That pooled line is
only a direction check, because the same era appears for many targets. Read
strictly, this window leans toward the lattice but does not prove a gap.

Run: `python backtest_targets.py --blend` (writes
`numerai_v6_multitarget_holdout.json`, with `per_target[<target>].paired`).

### Longer window: the 2023-2024 slice

To test the same question on older, unused data, the fit now stops at
2022-12-31 and scoring covers 2023-01-01 to 2024-12-31. That window has **104
eras**, 9,576 sampled rows, 24 tickers per era, the same 11 targets and the
same forge. Output: `numerai_v6_longwindow_holdout.json`.

Run:

```bash
python backtest_targets.py --start 2019-01-01 --cutoff 2022-12-31 \
  --end 2024-12-31 --rows-per-era 24 --blend \
  --out numerai_v6_longwindow_holdout.json
```

For the lattice alone, **6 of 11 targets were positive**, mean of means
**-0.0012**, median **+0.0018**, mean Sharpe **-0.007**. For the raw ridge
alone, **11 of 11 targets were positive**, mean of means **+0.0170**. Best
blend by era mean was forge weight **0.25** at **+0.0190**; pure lattice was
last at -0.0012.

Paired test on this longer window: the lattice was ahead on **0 of 11 targets**,
median difference **-0.0169** per era. The pooled line (1,144 era-target pairs)
was: mean difference **-0.0182**, t **-2.37**, t p **0.018**, Wilcoxon p
**0.027**, lattice ahead in 543 of 1,144 pairs. One target reached Wilcoxon
p < 0.05: `target_factor_feat_neutral_60` (lattice -0.0122, raw ridge +0.0364,
difference -0.0486, 44 of 104 eras ahead, t -2.13, p 0.031).

Read honestly: on the 2025-2026 window the lattice leans ahead but the test
cannot prove it. On the longer 2023-2024 window the raw ridge is ahead, and
the paired test supports that lead. So the lattice-over-ridge gap is a recent-
window result, not a stable property across both windows. The 0.25 blend was
the only blend that was positive on all 11 targets in both windows' blend
tables is **not** true for 2025-2026 (8 of 11 at 0.25 there); the correct
statement is that 0.25 was best on the long window and mid-pack on the short
one.

## Benchmark 3 — Hugging Face dataset

`ARotting/evolino-pocket-mackey-glass` (`mackey_glass_test.csv`, 800
normalised steps, downloaded through `huggingface_hub` and cached). Windows
of 8 steps, 70/30 chronological split, ridge readout with train-only linear
recalibration. Run: `python bench_hf.py --horizons 1 4 8`.

| Horizon | Model | RMSE | Rank corr |
|---|---|---|---|
| 1 | ridge on raw features | **0.0049** | 1.000 |
| 1 | old Ghost-Lattice | 0.0055 | 1.000 |
| 1 | Phantom projection OFF | 0.0150 | 0.999 |
| 1 | Phantom projection ON | 0.0662 | 0.996 |
| 4 | old Ghost-Lattice | **0.0791** | 0.987 |
| 4 | ridge on raw features | 0.0860 | 0.986 |
| 4 | Phantom projection OFF | 0.1343 | 0.976 |
| 4 | Phantom projection ON | 0.2394 | 0.961 |
| 8 | old Ghost-Lattice | **0.2265** | 0.935 |
| 8 | Phantom projection OFF | 0.3130 | 0.899 |
| 8 | ridge on raw features | 0.3584 | 0.882 |
| 8 | Phantom projection ON | 0.3590 | 0.919 |

On this 1-D window task the old tanh forge wins on RMSE at every horizon while
Phantom keeps comparable rank correlation. Phantom's advantage on Mackey-Glass
in Benchmark 1 came from 800 training windows on a long series; with 554
windows of only 8 steps the complex reservoir has less recurrent context to
exploit; its advantage is confined to long 1-D trajectories in these benchmarks.

## Cross-feature models (gradient-free)

Two hand-built interaction models, no gradients and no trees, evaluated with the
exact same rows as the ridge baseline below (1,000 tickers, 2,400 readout rows,
60 test eras, 600 rows/era, 36,000 test rows).

- `CrossLattice` -- era ranks -> per-group mean/std/tail -> pairwise group
  crosses -> ternary random projection -> quadratic tensor sketch -> row x era
  regime terms -> fixed tanh ELM -> closed-form ridge.
- `RankQuad` -- era ranks + the top-L PCA scores of those ranks + every pairwise
  product of those L scores -> closed-form ridge.

### Result: broad cross maps versus linear ridge

Across 10 `CrossLattice` configurations (`sweep_cross_lattice.py`,
`numerai_v6_cross_lattice_sweep.json`) every variant loses to the plain linear
ridge: best case +0.0167 era-mean for k=128 against +0.0360 for raw ridge, and
paired per-era t between -6.0 and -8.6. A single full-resolution run
(`numerai_v6_cross_lattice_full.json`) gives -0.0140 / Sharpe -0.31. Random
cross-feature expansions on 2,400 rows did not regularise into signal in this sweep.

### Result: the low-rank quadratic carries signal at parity with linear

`probe_rank_quad.py`, global-permutation and sign-flip nulls, 6 seeds each
(`numerai_v6_rankquad_probe_2400r.json`). Raw ridge on the same rows: +0.0360 /
Sharpe 0.83.

| L | dim | era-mean | Sharpe | global null | z vs null |
|---|---|---|---|---|---|
| 0 | 100 | +0.0307 | 0.62 | +0.0064 +- 0.0138 | 1.8 |
| 8 | 144 | +0.0308 | 0.64 | +0.0000 +- 0.0155 | 2.0 |
| **16** | 252 | **+0.0420** | **1.00** | -0.0013 +- 0.0151 | **2.9** |
| 24 | 424 | +0.0355 | 0.95 | +0.0002 +- 0.0172 | 2.1 |
| 32 | 660 | +0.0280 | 0.55 | +0.0005 +- 0.0164 | 1.7 |

So the quadratic terms carry genuine signal (L=16 is ~2.9 SD above a strict
null, with an interior peak -- L=32 decays), but the gain over plain linear
ridge is +0.0060 at paired t = +1.22 over 60 eras (35/60 positive): **not
significant**. An earlier "+0.03 null" was an artefact of 8 readout rows per
era; at 20/era under a within-era shuffle it drops to +0.015, and a global
permutation to ~0.0.

### Result: the alpha grid edge was not the constraint

`probe_rankquad_alpha.py` (`numerai_v6_rankquad_alpha_2400r.json`). The
leave-one-out choice sat on the top of the old grid (1e4), so the grid was
extended to 1e7. The held-out curve is flat, not rising: 1e4 -> +0.0420,
1e5 -> +0.0420, 1e6 -> +0.0418, 1e7 -> +0.0418. A per-block (anisotropic)
penalty therefore has nothing to recover here, and L is a broad plateau
rather than a tuned optimum: L=12 +0.0414, L=16 +0.0420, L=20 +0.0414.

Files: `cross_lattice.py`, `run_cross_lattice_eval.py`,
`sweep_cross_lattice.py`, `probe_rank_quad.py`, `probe_rankquad_alpha.py`.

## Readout standardisation: the CP28 fix (2026-12-24)

The live CP28 readout was fit on raw gauge-invariant features without column
scaling. The 10,092 features do not share one variance, so the ridge penalty
was uneven. The live scores were near zero and slightly negative. Fitting the
same CP28 features after column standardisation (readout mean/std) fixed the
fold result.

Fold check: 320-ticker oven, 32 sampled rows per labeled era, fit on the last
17 labeled eras (544 rows) before each test window, test on the next 17 labeled
eras, `target_jupiter_60`, alpha 1000, projection off. All rows use the same
sample and the same test eras.

| readout | 2025 May-Aug | 2026 Jan-Apr | 2026 May-Aug |
|---|---|---|---|
| raw ridge baseline (100 features) | +0.0976 | +0.0818 | +0.0861 |
| CP28, raw features (old live path) | -0.0706 | +0.1293 | +0.0246 |
| CP28, column-standardised features | **+0.0574** | **+0.1367** | **+0.1846** |

A second sample with 40 rows/era gave +0.0010 / +0.1172 / +0.1106 at alpha
1000. The improvement is not uniform across every fold, but standardisation
removed the negative folds and made the recent folds clearly positive. Live
`generate_round1409.py --refit` now standardises the CP28 features and applies
the same readout statistics to the live rows. Round 1427 was resubmitted with
this readout.

## Live submission

Three scripts, in order. `fetch_numerai_data.py --live` refreshes `live.parquet`
from the Numerai dataset API (downloads need no credentials), archiving the
previous snapshot as `live_<era>.parquet` rather than overwriting it.
`write_live_submission.py --round N` fits the ridge readout on 2,400 rows spread
over 120 eras, predicts the live universe, rank-scales into (0, 1], writes
`submissions/live_round<N>.csv`, then re-reads that file and checks row count,
ticker uniqueness, finiteness, ties and agreement with `live_example_preds.csv`
before reporting success. `--upload` submits it and needs `NUMERAI_PUBLIC_ID`
and `NUMERAI_SECRET_KEY` in `NMR-API-KEY.env`. `check_round_result.py --round N`
reports the score once Numerai has produced one, exiting 2 while the round is
still pending so a scheduled check cannot read "not scored" as "scored badly".

The writer refuses a live snapshot older than 7 days. That gate exists because
the previous path had no such check and shipped a file for a round that had
already closed.

The second live slot is the CP28 model. Since round 1430 it uses the complex
boosted decision tree readout (`generate_tree_live.py --round N`): depth 3,
50 trees, shrinkage 0.02, shrinking leaves with lam 20, readout cap 40 rows
per era (680 rows over the last 17 labeled eras), projection OFF, wrapped
phase features OFF. This config scored +0.0495 mean per-era Spearman in the
gap-17 backtest (6/8 folds positive; see `COMPLEX_TREE_FINDINGS.md`). It builds
`submissions/phantom_round<N>.csv` and checks ticker coverage against the
round example before writing the meta file. Upload it to the phantom model id.
The earlier standardised ridge readout (`generate_round1409.py --refit`) is
kept as a fallback. Latest phantom slots:

- round 1424: `phantom_round1424.csv`, 7,022 rows, id `6c9685c6-…`
- round 1427: `phantom_round1427.csv`, 7,009 rows, id `278ee923-…`
  (resubmitted with the standardised CP28 readout)
- round 1428: `phantom_round1428.csv`, 7,000 rows, id `c724e9f7-…`
  (standardised CP28 readout)

The other live slot (`starlabxai`) is the plain ridge readout on 100 raw
features. No old tanh Ghost-Lattice is in a live slot right now; the live
pair is the CP28 complex tree and the ridge baseline. Both slots submit once
per open round; each model slot carries its own stake.

| round | file | tickers | Spearman vs example |
|---|---|---|---|
| 1409 | `phantom_round1409.csv` | 7,055 | +0.0563 (4.4 sd above chance) |
| 1412 | `live_round1412.csv` | 7,022 | +0.0252 |
| 1414 | `live_round1414.csv` | 7,023 | +0.0331 |
| 1418 | `live_round1418.csv` | 7,011 | +0.0275 |
| 1419 | `live_round1419.csv` | 7,010 | +0.0287 |
| 1421 | `live_round1421.csv` | 7,036 | +0.0236 |
| 1428 | `live_round1428.csv` | 7,000 | +0.0200 |

Round 1412 was submitted as `c2e3b542-983a-4258-9b50-ab4cf471bd2e`, round 1414
as `721fa89a-8678-4fc4-8958-6326da710007` (7,023 tickers) and round 1418 as
`live_round1418.csv` (7,011 tickers, live era 2026-12-10). Round 1419 was
written from live era 2026-12-11 (7,010 tickers) and uploaded as submission id
`ed8cf35a-ca4d-4211-a1b1-3fdcb09fd95a`; its meta file is
`submissions/live_round1419_meta.json`. Round 1421 was written from live era
2026-12-15 (7,036 tickers, matching the example universe) and uploaded on
2026-12-17 as submission id `08b647df-fbf6-429c-9f23-2dc2b7355e8e`; its meta
file is `submissions/live_round1421_meta.json`. Canonical scoring for
1412 runs 2026-12-09 to 2027-03-02, so its definitive number lands in March; the
first interim CORR appears a few days after close.

Day-one canon prints, round 1414 (2026-12-11): neutral MMC +0.0028 (69th
percentile), neutral CORR +0.0030 (78th), neutral BMC +0.0026 (72nd), CORR to
the meta model +0.0632, season score 0.113. Rounds 1412 and 1413 printed neutral
MMC +0.0209 and +0.0122 on their first day.

`live_submit.py` is kept untouched as the record of the old path. It writes the
header `ticker,prediction` with integer row indices as the ticker and reads a
snapshot ending 2026-01-09, so its output is not submittable. Do not use it.

## Rank-gaussianization: the free FNC lever

Measured on the agreed `--test-cap 320` / 320-ticker baseline, per-era
`r -> Phi^-1(rank/(n+1))` applied to the combined ensemble:

| model | era-mean | Sharpe | FNC |
|---|---|---|---|
| ridge + RankQuad L=16 | +0.0409 | +0.72 | +0.0034 |
| ridge + RankQuad L=16 + rank-gauss | +0.0409 | +0.72 | **+0.0198** |
| all 4 (ridge/xgb/phantom/rq) | +0.0279 | +0.56 | +0.0134 |
| all 4 + rank-gauss | +0.0279 | +0.56 | **+0.0275** |

Era-mean and Sharpe are unchanged **by construction** (the transform is monotone
inside each era, so Spearman and the era correlation vector are identical).
Only the Pearson-based FNC moves: +0.0034 -> +0.0198, a 5.8x gain for zero cost.
This is the one mechanism from the Elbalor list that pays for itself.

## Partial era-wise neutralization: a dial, not alpha

| beta | era-mean | Sharpe | FNC |
|---|---|---|---|
| 0.00 | +0.0414 | +0.57 | -0.0097 |
| 0.25 | +0.0346 | +0.37 | -0.0001 |
| 0.50 | +0.0245 | +0.29 | +0.0077 |
| 0.75 | +0.0198 | +0.25 | +0.0098 |
| 1.00 | +0.0165 | +0.21 | +0.0133 |

Strictly monotone trade. There is no beta in (0.25, 0.75) that raises FNC without
paying era-mean and Sharpe, so neutralization is an exposure dial, not a source
of alpha. Full neutralization (beta=1.0) buys +0.0110 FNC for -0.0249 era-mean
and -0.36 Sharpe.

## Unified Ghost-Lattice with the exact permutation gate

`ghost_lattice/unified_lattice.py` implements the multi-scale fading-memory
state plus a **max-statistic permutation gate**: for every node the best of all
candidate splits is compared to the (1-alpha) quantile of `max_k T(s_k)` under
within-era target permutation. That is exact family-wise error control at
`alpha`, finite sample, with no Gaussian, asymptotic or cross-era assumption.

| alpha_gate | splits admitted | lattice alone (era-mean / Sharpe / FNC) |
|---|---|---|
| 0.05 | 0 | constant (adds nothing, gamma=0) |
| 0.50 | 50 | **-0.0178 / -0.30 / -0.0050** |

The gate at 5% refuses every split; at 50% it admits 50 and those splits *lose*
out of sample. Both outcomes are the gate working correctly: the exact
certificate buys "cannot overfit" by forbidding "must find structure". On this
data the honest number of certified splits is zero.

### Wider era panels: widening does not certify

`probe_lattice_gate.py --eras N --per-era M --tickers T`, best candidate vs the
5% max-statistic threshold:

| tickers | eras | rows/era | rows | best T | tau @5% | T/tau | winner |
|---|---|---|---|---|---|---|---|
| 320 | 30 | 80 | 2,400 | 6.70 | 7.46 | 0.90 | feature 55 |
| 320 | 60 | 80 | 4,800 | 8.33 | 9.01 | 0.92 | feature 201 |
| 320 | 120 | 80 | 9,600 | 10.45 | 10.87 | 0.96 | feature 282 |
| 320 | 120 | 40 | 4,800 | 10.87 | 10.97 | 0.99 | feature 83 |
| 320 | 240 | 40 | 9,600 | 12.87 | 14.30 | 0.90 | feature 123 |
| 1000 | 60 | 200 | 12,000 | 7.75 | 8.67 | 0.89 | feature 119 |
| 1000 | 120 | 200 | 24,000 | 10.34 | 10.69 | 0.97 | feature 121 |

Ten-fold more rows (2,400 -> 24,000) and four-fold more eras does **not** close
the gap: `T/tau` moves 0.90 -> 0.97 and never crosses 1. Decisively, the winning
feature is **different in every panel** (55, 201, 282, 83, 123, 264, 119, 121).
A genuine split would recur across panels; this one does not. There is no stable
structure for the gate to certify at 5%, which is why it admits nothing.

### Smaller candidate pool and depth-2

`n_candidates` had been silently ignored by `_candidates` (it always sampled
`subsample_features x dim` features, i.e. ~300 masks). It now bounds the mask
count, which matters because the gate's threshold is a **max** over the family:
halving the pool must lower `tau`. It does. So does the best `T`, by the same
amount, because the winner is drawn from the same noise field. 30 eras x 80 rows:

| masks K | best T | tau @5% | T/tau | tau @20% | tau @50% |
|---|---|---|---|---|---|
| 2 | 5.25 | 5.73 | 0.92 | 5.12 | 4.69 |
| 4 | 5.05 | 5.78 | 0.87 | 5.35 | 4.93 |
| 8 | 5.80 | 5.94 | 0.98 | 5.69 | 5.29 |
| 16 | 5.85 | 6.42 | 0.91 | 5.92 | 5.43 |
| 32 | 5.57 | 6.84 | 0.81 | 6.19 | 5.81 |
| 64 | 6.59 | 6.99 | 0.94 | 6.46 | 6.02 |
| 128 | 6.75 | 7.40 | 0.91 | 6.82 | 6.38 |

`tau` falls 7.40 -> 5.73 across two orders of magnitude of K, and `T/tau` stays
flat at 0.87-0.98: never crossing 1 anywhere. **Depth 2 and depth 3 are
bit-identical at every K** — depth only shapes the tree *after* a split is
admitted, so it cannot change the gate's verdict. Wider panels with the same
shrunk pools (120 and 240 eras, 40 rows/era) behave the same way: K=2 gives
7.81/9.55, K=8 8.43/10.12, K=32 10.05/10.42 at 120 eras; 11.19/12.93,
12.81/13.09, 12.42/13.61 at 240 eras. Best ratio in the whole sweep is 0.98.

This is what a correctly calibrated test must look like on noise: removing
candidates cannot create power, only abstain more cheaply. The 5% certificate
requires `T/tau > 1`, and nothing in this data reaches it.

### Interaction-aware state: real lift, no certificate

`build_multiscale_state(..., interactions=...)` adds pairwise products of the
decay channels — terms no linear readout on the base state can express:

- `"none"` — 300 base observables (3 scales x |h| and phase).
- `"cross"` — 750: adds, for each of the 3 scale pairs (a,b), a<b and each of
the 50 dims, `|h_a||h_b|`, `|h_a|.ph_b`, `ph_a.|h_b|`.
- `"full"` — 900: adds the within-scale `|h_a|.ph_a` coupling too.

At fixed family size the best candidate's `T` rises sharply. 30 eras x 80 rows:

| state | dim | K=8 | K=32 | K=128 |
|---|---|---|---|---|
| none | 300 | 5.80 | 5.57 | 6.75 |
| cross | 750 | **6.31** | **6.70** | 5.98 |
| full | 900 | 5.57 | 5.92 | 6.30 |

At K=8 and K=32 the cross state produced the first nominal 5% passes seen in
this investigation. Both dissolved under scrutiny:

1. **499-permutation, 5-seed threshold check.** `T` is fixed by the data, so only
   `tau` moves. K=8: `tau` 6.13/6.31/6.28/6.28/6.17 — passes on 4 of 5 seeds, a
   tie on the fifth (`T/tau` = 0.99-1.03, literal knife-edge). K=32: `tau`
   6.71/6.82/6.72/6.72/6.80, **fails on all five seeds**; its single pass under
   the earlier 99-permutation run was quantile-estimation noise.
2. **The winner was not stable.** K=32's winner (feature 55) is a base feature;
   only feature 635, a cross-scale product, recurred across panels. So it was
   tested as a **pre-specified single split** (`--feature 635`, a 2-candidate
   family with a far lower bar):

| panel | T (median / tail) | tau @5% | verdict |
|---|---|---|---|
| 320t, 30 eras x 40 | 4.04 / 3.74 | 5.68 | no |
| 320t, 120 eras x 40 | 9.05 / 7.71 | 9.57 | no |
| 320t, 240 eras x 40 | 11.60 / 11.36 | 12.58 | no |
| 1000t, 120 eras x 200 | 7.92 / 7.05 | 9.42 | no |

A pre-specified split gets the cheapest possible threshold and it still fails
everywhere. Two nominal passes out of 18 configurations is also what the global
null predicts (E[false passes] = 0.9 at alpha = 0.05).

**Conclusion:** cross-scale products are the most promising state augmentation
tried so far — they raise the strongest candidate's `T` ~9-20% at fixed family
size, the only lever found that does — but they do not reach the 5% bar on any
panel. `"full"` is worse than `"cross"`: the extra within-scale coupling dilutes
the family rather than helping it.

## Layout

- `ghost_lattice/core.py` — full implementation (complex + multi-scale + fixes).
- `ghost_lattice/__init__.py` — public API.
- `bench_full.py` / `bench_full_results.json` — continuous-systems benchmark.
- `bench_hf.py` / `bench_hf_results.json` — Hugging Face dataset benchmark.
- `backtest_targets.py` / `numerai_v6_multitarget_holdout.json` — one split,
  every v6.0 target, so the holdout is a distribution over labels.
- `numerai_v6_longwindow_holdout.json` — same test on the 2023-2024 slice
  (fit to 2022-12-31, 104 scored eras), with the paired lattice-vs-ridge test.
- `submissions/live_round1419.csv` + `live_round1419_meta.json` — round 1419
  export, uploaded 2026-12-14 (submission id `ed8cf35a-…`).
- `submissions/live_round1421.csv` + `live_round1421_meta.json` — round 1421
  export, uploaded 2026-12-17 (submission id `08b647df-…`).
- `submissions/phantom_round1427.csv` + `phantom_round1427_meta.json` — round
  1427 CP28 export with standardised readout, submitted 2026-12-24
  (submission id `278ee923-…`).
- `submissions/phantom_round1428.csv` + `phantom_round1428_meta.json` — round
  1428 CP28 export with standardised readout, submitted 2026-12-25
  (submission id `c724e9f7-…`).
- `run_phantom_numerai_eval.py` / `numerai_v6_phantom_eval.json` — Numerai
  60-era eval, projection ON vs OFF, CWMM*/FNC.
- `fetch_numerai_data.py` — refresh `live.parquet` and validation vintages from
  the Numerai API (unauthenticated; archives the previous snapshot).
- `write_live_submission.py` — write and validate `numerai_ticker,signal`;
  `--upload` submits it.
- `check_round_result.py` — report a round's score once Numerai scores it.
- `live_submit.py` — untouched legacy export; its output is not submittable.
- `wire_and_fit.py` — end-to-end cross-scale panel check.
- `ghost_lattice/unified_lattice.py` — unified Ghost-Lattice + exact
  max-statistic permutation gate.
- `neutralize_and_gaussianize.py` — beta-grid neutralization + rank-gauss probe.
- `probe_lattice_gate.py` — candidate T vs gate threshold diagnostic.
- `test_unified_lattice.py` — lattice vs core baseline at `--test-cap 320`.

## Branch status

- `code/` (main branch) is untouched and remains functional.
- `Phantom/` is the home of the final new Ghost-Lattice: state builder, exact
  permutation gate, submission pipeline and the live exports. The CP28 slot is
  now standardised after the fit (round 1427). Rounds 1412-1414 carry canon
  prints; the standardised CP28 score will print after round 1427 resolves.

## Submission policy

See `SUBMISSION_POLICY.md`. Every open round gets two submissions:
starlabxai (ridge) and phantom (CP28). Never submit only one.
