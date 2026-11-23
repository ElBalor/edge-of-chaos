# Paste-ready for `#dev-funding`

Discord caps a message at 2,000 characters. The block below is 1940, so it
posts in one message. Copy everything between the rules.

---

**Ghost-Lattice — Vanta SN8 order policy. Grant: testnet + mainnet registration**

Elbalor · heylelyaka@gmail.com
Post + code: github.com/ElBalor/edge-of-chaos/tree/main/The-Ghost-Lattice/code/tsps_integration

Backpropagation-free BTC/USD predictor for the SN8 5-min contract: Rheon gate → Ising reservoir → Volterra forge → convex readout solved in the dual. No gradients anywhere.

**The brutal benchmark, not the friendly one.** SN8 scores calendar days, weights the last 10 at 40%, counts crypto 10× toward the 10x cap, scales spread and slippage with leverage. I rebuilt the ledger in that shape, zero-filled every day I sat out, then re-priced every trade at up to 6× the official toll.

Held out (56 episodes, 118 days, 60.4% hit, 53 orders):
1× spread: **+31.95%** · Sharpe 2.79 · Omega 1.98 · max DD 9.96%
3× spread + 10 bps/leg: **+9.58%** · Sharpe 1.03 · still positive at six times the toll
Recency-weighted daily PnL +0.50%/day · last 10 days (40% of the weight) +9.78%
5,000 block resamples: P(net > 0) 92.3% · P(Sharpe > 2) 64.6%
Worst run: 8 straight losses, −10.4% rolling — unsmoothed
Four quarters, four positives: +72.3 / +28.5 / +18.0 / +11.9

Same window: buy & hold +4.28%, naive momentum −1.05%.
Contract score: weighted RMSE 0.1082 · 60 ms mean latency.

One command reproduces every figure. `release_manifest.json` hashes every artifact and the training data is published, so you can check the split for leakage.

All figures are offline holdout from recorded official history — not a claimed live rank. Not registered on any subnet yet.

**Ask: 0.5 TAO** — testnet netuid 116 first for a live run, then mainnet netuid 8. Both burns checked live before registering. No dev time, hardware, or API costs.

SS58 (coldkeypub, public): `5FYep5qG4oDaSJLCywgjmSfTcm8sSmLM48dadoWBXNeBGWru`

Weights go to any validator who wants to reproduce the score. No seed phrase, private key, or wallet password will be posted here.

---

## Notes before you post

- The SS58 in the block above is the real, already-created coldkeypub — no
  placeholder to fill in. It is public by design; never post anything but this.
- Post once. Reposting the same request daily is the fastest way to be muted
  in a grant channel — reviewers see it and it costs you credibility.
- Expect days, not minutes. A grant is a person reading this and approving a
  payment; there is no endpoint, command, or bot that issues one instantly.
- The netuid line is deliberate: testnet is **116**, mainnet is **8**. Netuid 3
  is retired TSPS numbering and will get you corrected in-channel.
