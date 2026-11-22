# Paste-ready for `#dev-funding`

Discord caps a message at 2,000 characters. The block below is 1,894, so it
posts in one message. Copy everything between the rules.

---

**Ghost-Lattice TSPS Miner — testnet + mainnet registration grant**

Elbalor · heylelyaka@gmail.com
Full post: github.com/ElBalor/edge-of-chaos/blob/main/The-Ghost-Lattice/code/tsps_integration/DEV_FUNDING_POST.md

Backpropagation-free BTC/USD predictor for the Vanta 5-min contract: Rheon gate → Ising reservoir → Volterra forge → convex readout. No gradients anywhere.

**Horizon-matched replay, official friction** (112 non-overlapping 100-bar episodes, 233 days, 16.7% time in market, 0.03% spread per leg + 10.95% APR carry, threshold and leverage chosen on the calibration half only):

Ghost-Lattice, held out: **+30.78% net** · Sharpe 3.03 · Omega 2.06 · 58.8% hit (30/51) · 9.2% max DD
Buy & hold, same window: +4.28% · Sharpe 0.54
Naive momentum, same window: −1.05%
Full sample: +194.97% · 64.4% hit · t = 3.49

Official contract score (1,000-window holdout, k=0.1): weighted RMSE 0.1082 · sparse 0.2441 · 60 ms mean latency

**Verify yourself:** artifacts + hashes: github.com/ElBalor/edge-of-chaos/tree/main/The-Ghost-Lattice/artifacts/tsps-official-5k · code: github.com/ElBalor/edge-of-chaos/tree/main/The-Ghost-Lattice/code/tsps_integration
`release_manifest.json` has a SHA-256 for every artifact, and the training data is published so you can check the split for leakage.

**Not claiming:** offline holdout numbers, not live rank or emissions. I have not run the live validator, so I will not rank myself against miners I cannot see. Not registered on any subnet yet.

**Ask: 0.5 TAO** — testnet netuid 116 first for a live run, then mainnet netuid 8 to compete for emissions. Both burns checked live before registering. No dev time, hardware, or API costs.

SS58 (coldkeypub, public): `5FYep5qG4oDaSJLCywgjmSfTcm8sSmLM48dadoWBXNeBGWru`

Weights go directly to any validator who wants to reproduce the score. No seed phrase, private key, or wallet password will be posted here.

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
