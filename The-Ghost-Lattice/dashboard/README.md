# Ghost-Lattice × Numerai telemetry

A dark HUD that puts the model's evidence next to the live tournament: per-era
correlation, rolling stability, block scores, the public leaderboard, the round
clock, and the signal file actually exported. No keys are required — the
Numerai round and leaderboard endpoints are public.

```
dashboard/
  server.py          FastAPI service (6 endpoints, TTL-cached Numerai calls)
  static/index.html  the dashboard (vanilla JS + canvas, no CDN, works offline)
  requirements.txt   fastapi, uvicorn, numerapi
  (../../render.yaml) one-click Render blueprint, kept at the repo root
```

## Run locally

```bash
cd The-Ghost-Lattice/dashboard
pip install -r requirements.txt
uvicorn server:app --port 8080
# open http://127.0.0.1:8080
```

The service reads artifacts from `../code`:

| Artifact | Used for |
| --- | --- |
| `numerai_retrain_results.json` (or `numerai_v6_eval_results.json`) | scores, blocks, per-era curve |
| `submissions/*.csv` | current submission, signal stats, strongest names |
| `numerapi` public API | round number/times, leaderboard |

Everything on screen is a real number from one of those two sources. If a
source is missing the panel says so; nothing is placeholdered.

## Deploy on Render

`render.yaml` sits at the **repository root** (`Edge-Of-Chaos/render.yaml`), because
Render only auto-detects the blueprint there; it sets `rootDir:
The-Ghost-Lattice/dashboard`. On Render choose **New +** then **Blueprint**, pick
the repo, and approve. Or by hand:

- **Build:** `pip install -r requirements.txt`
- **Start:** `uvicorn server:app --host 0.0.0.0 --port $PORT`
- **Health check:** `/api/health`

Optional environment variables:

| Variable | Effect |
| --- | --- |
| `NUMERAI_USERNAME` | highlights our row on the leaderboard |
| `NUMERAI_PUBLIC_ID`, `NUMERAI_SECRET_KEY` | enables private endpoints later |
| `GL_CODE_DIR` | override where the results JSON / submissions live |

## Hosting the model itself

The trained state is **284 KB** (`gate.pt` + `model.npz` + `model.json`), so the
artifact is trivially hostable. Inference is heavier than the artifact: the
forge runs through PyTorch, so a container needs roughly 300–400 MB resident.
On Render that means the Starter instance (2 GB) rather than the 512 MB free
tier; the free tier will OOM while featurising a live round.

Numerai does not host custom inference services. The model runs where we run
it, and the dashboard is the window into it.
