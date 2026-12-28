# Ghost-Lattice × Numerai command deck

A 3D telemetry deck for our Numerai model slots (starlabxai and phantom):
round ledger with each slot's submission and latest score, score canon,
orthogonality gates, the live prediction file, the account, and a guarded
uplink that can submit a CSV to Numerai. Dark, mobile-first, real data only.
The per-round model list merges Numerai's score and filename records with
`Phantom/submissions/submission_log.json`, so a fresh upload shows its own file
name before Numerai's filename list refreshes.

```
dashboard/
  server.py              FastAPI service + guarded upload/writer jobs
  static/index.html      shell, import map, deadline strip
  static/app.js          data binding, panels, charts, alerts, uplink
  static/scene.js        Three.js core / round orbit / peers / signal cloud
  static/style.css       dark tech-gothic layout, desktop + mobile
  requirements.txt       fastapi, uvicorn, numerapi, numpy, pandas, pyarrow
  (../../render.yaml)    Render blueprint at the repository root
```

Three.js and GSAP load from CDNs; everything else is local.

## Run locally

```bash
cd The-Ghost-Lattice/dashboard
pip install -r requirements.txt

# optional: makes account panels and uploads work
set -a; source ../Phantom/NMR-API-KEY.env; set +a

uvicorn server:app --port 8090
# http://127.0.0.1:8090
```

Without the two Numerai variables the deck still works in **read-only** mode:
rounds, score configs, daily scores, public leaderboard, submissions and the
signal matrix are public. Account panels show the credential notice, and
`POST /api/upload` / `POST /api/generate` return `403`.

## Submitting from the deck

**Yes — where the server holds the key.** The browser never receives
`NUMERAI_SECRET_KEY`; it posts to the server, which validates the CSV
(header, row count, unique tickers, finite signals in `[0,1]`, non-zero
spread) and calls `numerapi.upload_predictions`.

1. Open **Uplink** (`#uplink`).
2. Pick a CSV from `Phantom/submissions/`.
3. Confirm the transmission checkbox and press **transmit**.
4. The newest submission for the round is the one that counts — re-uploading
   the same file creates a second submission, not an update.

`run writer` regenerates a CSV with `write_live_submission.py` and streams its
log; tick “upload after validation” to submit in the same job. That path needs
the Numerai data snapshots and the local `Phantom/` tree, so it is local-only.

### Read-only vs upload on Render

A public URL plus `NUMERAI_SECRET_KEY` means anyone who finds the page can
submit for you. If you enable uploads on Render, also set
`GL_UPLOAD_TOKEN`; the server then requires that value in the `X-Ghost-Key`
header, which the Uplink panel sends from its **upload key** field.

## Deploy on Render

Blueprint link:

```
https://render.com/deploy?repo=https://github.com/ElBalor/edge-of-chaos
```

`render.yaml` lives at the repository root. Values to fill:

| Field | Value |
| --- | --- |
| Blueprint / repo | `ElBalor/edge-of-chaos` |
| Service name | `ghost-lattice-numerai` |
| Root directory (from blueprint) | `The-Ghost-Lattice` |
| Build command | `pip install -r dashboard/requirements.txt` |
| Start command | `cd dashboard && uvicorn server:app --host 0.0.0.0 --port $PORT` |
| Health check | `/api/health` |
| Plan / region (from blueprint) | free / oregon |

Environment variables:

| Variable | Value | Needed for |
| --- | --- | --- |
| `PYTHON_VERSION` | `3.11.9` | pinned |
| `NUMERAI_USERNAME` | `starlabxai` | our row on the leaderboard |
| `NUMERAI_MODEL_ID` | `cfcff807-6e50-440e-be50-74b52758054c` | starlabxai score + submission mapping |
| `NUMERAI_PHANTOM_MODEL_ID` | `e0fb9591-2169-4c2a-8644-1df5f576da09` | phantom score + submission mapping (defaults to this) |
| `NUMERAI_PUBLIC_ID` | from your Numerai API key | account panels, uploads |
| `NUMERAI_SECRET_KEY` | from your Numerai API key | account panels, uploads |
| `GL_UPLOAD_TOKEN` | any long random string | gates uploads on a public URL |

`NUMERAI_PUBLIC_ID`, `NUMERAI_SECRET_KEY` and `GL_UPLOAD_TOKEN` are marked
`sync: false` in `render.yaml`: Render prompts for them during Blueprint
creation and does not store them in git. You do **not** need a key just to
view rounds, scores, peers or predictions.

### Keeping the free instance awake

Free plans spin down after ~15 minutes with no traffic, and the next visitor
waits 30-60 s for a cold boot (sometimes it just looks down). GitHub's
`*/5` cron can be delayed for hours, so `.github/workflows/keep-alive.yml` now
runs one job for about 5h30m, pinging `https://edge-of-chaos.onrender.com/api/health`
every 4 minutes, then dispatches the next run before it exits. One free service
is ~730-744 hours/month and the free allowance is 750, so a single always-warm
deck fits; a second free service would not.

If the service is renamed, change `SITE` in that workflow. GitHub disables
scheduled workflows after 60 days with no repository activity, so any commit
re-enables the loop.

Render only runs a service that built successfully. If the build log shows
`Could not open requirements file`, the service is configured without a root
directory; the shims at `requirements.txt` and `The-Ghost-Lattice/requirements.txt`
make that default command resolve to the dashboard's dependency list.

### What Render cannot show

`data/Numerai/` is gitignored, so the deployed instance has no live feature
matrix. Feature exposures are therefore served from the committed
`dashboard/data/live_feature_snapshot.json` (see below). The 3D signal cloud
needs raw feature values, so its projection is skipped; the signal table,
histogram, rounds, scores, orthogonality, peers, account and uploads are
unaffected.

### Feature exposure snapshot

```bash
python live_feature_snapshot.py --force
# writes data/live_feature_snapshot.json
```

For every archived submission it correlates the signal with the current
`live.parquet` feature matrix and keeps the top 16 absolute loadings. The file
is ~7 KB for three submissions, so it is committed. `/api/predictions` prefers
a live join when `live.parquet` exists and otherwise falls back to this
snapshot, marking `exposure_source: "snapshot"`. Rebuild it after each upload;
older rounds without an entry simply show “feature join unavailable”.

## Validation-era orthogonality

The Orthogonality sector also shows a **historical** similarity: per-era
Spearman correlation between Phantom and Numerai's published validation
reference predictions, on eras after the retrain holdout start
(`2026-02-06` → `2026-11-20` at build time).

```bash
python validation_orthogonality.py --force
# writes data/validation_orthogonality.json
```

It prefers `meta_model.parquet` when present and otherwise uses
`validation_example_preds.parquet` and `validation_benchmark_models.parquet`.
For v6.0 Numerai no longer serves `meta_model.parquet`, and the example
predictions are byte-identical to the `lgbm_jupiter_60` benchmark, so the
builder collapses them into one reference. The JSON is committed, so a Render
deployment can serve the panel without the (gitignored) parquet snapshots.

Caveat: low or negative correlation means the model is unlike the crowd; it is
not evidence of alpha. Only NCORR/NMMC after scoring judge that.

## Live score polling

The Scores sector polls `/api/scores?round=N&live=1` every 30 seconds while
it is open and the round's canon window is within 7 days. `live=1` drops the
server cache TTL from 180 s to 25 s, so Numerai is not hit on every tick.

When the first `canon_*` value (for example `canon_neutral_corr`) appears, the
panel re-renders and toasts the metric; polling then stops, because the panel
shows the print as it landed. If the boot fetch failed or was aborted, the
panel retries every 15 s for up to five minutes before giving up.

Round 1412's canon configs start at 2026-12-08 23:00 UTC, so that is when its
canon values can first print.

## First canon print archive

A canon value lands on a scoring day whether or not anyone is looking. `track_canon.py`
reads the public submission scores and records the first print of every canon
metric in `data/canon_prints.json`; `.github/workflows/canon-watch.yml` runs it
every 30 minutes and commits the file when it changes. `/api/canon-print` serves
the artifact, so the Scores panel can say when the print landed even if the tab
was closed and the free instance was asleep.

```bash
python track_canon.py            # exit 0 = already current, 10 = rewritten
```

The script never replaces an earlier `first_print_at`, so re-running it is safe.
Round 1418's canon window opens 2026-12-17, and the first row it archives for
that round is the print the deck then shows.

## Scheduled job status on the deck

The Account panel now also shows the two scheduled GitHub jobs:
`keep-alive.yml` (the 5-minute health ping) and `canon-watch.yml` (the canon
archive). The server reads the latest run of each job from the public GitHub
runs API, caches it for 60 seconds, and returns it in `/api/overview` as
`workflows` and `workflows_failing`; `/api/workflows` returns the same list
on its own.

If a job fails, or GitHub cannot be read, the panel shows a red or yellow
note and a table with the job name, its state, its last run time, and a link
to that run. A missing recent run also warns, because GitHub stops scheduled
jobs after 60 days with no repository activity. This makes a silent stop of
the ping or the canon archive visible on the deck, not only in the GitHub
Actions tab.

Optional variables: `GL_GITHUB_REPO` (default `ElBalor/edge-of-chaos`) and
`GL_GITHUB_TOKEN`. Set the token only if the repo becomes private; it is read
from the environment and is never sent to the browser.

## Round alerts

The strip under the header shows the current round’s close countdown and turns
red inside six hours. **enable alerts** asks for browser notification
permission and fires at 24 h, 6 h and 1 h before close, once per round.

This is a browser notification with the tab open — there is no email, SMS or
service-worker push, so a closed tab receives nothing.

## Layout

Desktop: 3D stage with a persistent metric readout and a right-hand console.
≤1100 px: the console becomes a bottom sheet and the rail moves to the bottom.
≤700 px: header chips compress, the 3D stage keeps the top `42dvh`, the console
becomes a `68dvh` bottom sheet above the rail, stat grids stay two-up, and
tables/buttons reflow.

## API

Public: `/api/config`, `/api/health`, `/api/model`, `/api/round`,
`/api/rounds`, `/api/leaderboard`, `/api/predictions`, `/api/submissions`,
`/api/signal`, `/api/workflows`.

Authenticated: `/api/overview`, `/api/scores`, `/api/score-series`,
`/api/orthogonality` (partly public), `POST /api/upload`,
`POST /api/generate`, `/api/jobs/{id}`.

Artifact: `/api/validation-orthogonality` (served from
`dashboard/data/validation_orthogonality.json`, no Numerai key needed).

Credentials are read from the environment only; no endpoint echoes them.
