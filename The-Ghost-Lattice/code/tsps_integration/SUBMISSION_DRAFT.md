# TSPS / Ghost-Lattice miner submission

**Applicant:** Elbalor  
**Contact:** heylelyaka@gmail.com  
**Project:** Ghost-Lattice TSPS Miner  
**Upstream revision:** `5660ff464526daaf2fe2d63e6d0a5ad1416071f5`

## Request

I am requesting registration support for a reproducible Ghost-Lattice miner
on Vanta testnet netuid 116, followed by mainnet netuid 8 after testnet
validation. The model preserves the Ghost-Lattice backpropagation-free
Rheon/Ising/Volterra architecture and adapts only the TSPS convex readout.

## Verified evidence

- 1,000 official-history temporal holdout windows
- Mean weighted RMSE: **0.1081623850**
- Median weighted RMSE: **0.0932747084**
- Mean inference latency: **0.0602 s**
- p95 inference latency: **0.1122 s**
- Output: 100 future BTC/USD closes
- Deterministic hash/reveal protocol checks passed
- Artifact SHA-256 manifest included in `release_manifest.json`

## Public wallet address

`5FYep5qG4oDaSJLCywgjmSfTcm8sSmLM48dadoWBXNeBGWru`

No seed phrase or private key belongs in this document.

Evidence: `GRANT_BRIEF.md`, `artifacts/tsps-official-5k/evidence.json`, and
`artifacts/tsps-official-5k/release_manifest.json`.
