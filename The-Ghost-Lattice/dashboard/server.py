#!/usr/bin/env python3
"""Ghost-Lattice x Numerai command deck.

A single FastAPI service that turns the model's artifacts and the live
tournament into one navigable surface.

Public (no key required)
------------------------
    GET  /api/health            liveness + uptime
    GET  /api/config            what this deployment is allowed to do
    GET  /api/model             retrain metrics, blocks, per-era curve
    GET  /api/round             current round + countdown
    GET  /api/rounds            recent rounds, score configs, our files
    GET  /api/leaderboard       public model leaderboard
    GET  /api/predictions       one exported CSV + feature exposures
    GET  /api/submissions       exported CSVs on disk
    GET  /api/signal            signal histogram for one file
    GET  /                     the command deck

Authenticated (NUMERAI_PUBLIC_ID + NUMERAI_SECRET_KEY present)
-------------------------------------------------------------
    GET  /api/overview          account, models, stake, payouts, rank
    GET  /api/scores            canonical +/- daily scores for a round
    GET  /api/score-series      every scoring day for a round
    GET  /api/orthogonality     similarity vs meta / benchmark / example
    POST /api/upload            validate + upload an existing CSV
    POST /api/generate          run write_live_submission.py as a job
    GET  /api/jobs/{id}         job status + captured log

Credentials never reach the browser.  If a key is configured the upload
routes work; if not they return 403 and the deck stays read-only.  Set
GL_UPLOAD_TOKEN to additionally require an `X-Ghost-Key` header.

Numbers come from real artifacts only:

  * `code/numerai_retrain_results.json` (preferred) or
    `code/numerai_v6_eval_results.json` for model performance
  * `numerapi` for rounds, scores, account and leaderboard
  * `Phantom/submissions/*.csv` + the live snapshot for predictions
"""

from __future__ import annotations

import csv
import json
import math
import os
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import Body, FastAPI, Header, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

APP_DIR = Path(__file__).resolve().parent
CODE_DIR = Path(os.environ.get("GL_CODE_DIR", APP_DIR.parent / "code"))
STATIC_DIR = APP_DIR / "static"
PHANTOM = Path(os.environ.get("GL_PHANTOM_DIR", APP_DIR.parent / "Phantom"))
# Phantom/ is the home of every live submission we actually send.
SUBMISSIONS = Path(os.environ.get(
    "GL_SUBMISSIONS_DIR", PHANTOM / "submissions"))
# Live/train snapshots live next to the other Numerai data.
DATA_ROOT = Path(os.environ.get(
    "GL_DATA_DIR", APP_DIR.parents[1] / "data" / "Numerai" / "v6.0"))

VAL_ORTHO = APP_DIR / "data" / "validation_orthogonality.json"
FEATURE_SNAPSHOT = APP_DIR / "data" / "live_feature_snapshot.json"
# First canon print per round, archived by dashboard/track_canon.py.
CANON_PRINTS = APP_DIR / "data" / "canon_prints.json"

# Scheduled automation lives in the repo's GitHub Actions.  Checks are read
# from the public runs API so a failed keep-alive or canon-watch run is visible
# on the deck instead of only in the Actions tab.
GITHUB_REPO = os.environ.get("GL_GITHUB_REPO", "ElBalor/edge-of-chaos").strip()
GITHUB_TOKEN = os.environ.get("GL_GITHUB_TOKEN", "").strip()
WORKFLOWS = (
    {"file": "keep-alive.yml", "name": "keep-alive",
     "job": "pings /api/health every 4 minutes and hands off the next run"},
    {"file": "canon-watch.yml", "name": "canon-watch",
     "job": "archives each round's first canon print"},
)

USERNAME = os.environ.get("NUMERAI_USERNAME", "starlabxai").strip()
MODEL_ID = os.environ.get(
    "NUMERAI_MODEL_ID", "cfcff807-6e50-440e-be50-74b52758054c")
PHANTOM_MODEL_ID = os.environ.get(
    "NUMERAI_PHANTOM_MODEL_ID", "e0fb9591-2169-4c2a-8644-1df5f576da09")
os.environ.setdefault("NUMERAI_MODEL_ID", MODEL_ID)

# Every model slot we submit to.  The deck shows each slot's submission and
# score for every round.
MODELS = (
    {"key": "starlabxai", "name": "starlabxai", "model_id": MODEL_ID,
     "architecture": "phantom-ridge-readout"},
    {"key": "phantom", "name": "phantom", "model_id": PHANTOM_MODEL_ID,
     "architecture": "complex-tree CP28 readout (projection off)"},
)


def _model_by_key(key: Optional[str]) -> Optional[Dict[str, str]]:
    for m in MODELS:
        if m["key"] == key:
            return m
    return None

STARTED = time.time()

app = FastAPI(title="Ghost-Lattice Numerai Command Deck", version="2.0.0")


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

_CACHE: Dict[str, tuple[float, Any]] = {}


def cached(key: str, ttl: float, fn):
    now = time.time()
    hit = _CACHE.get(key)
    if hit and now - hit[0] < ttl:
        return hit[1]
    value = fn()
    _CACHE[key] = (now, value)
    return value


def bust(*prefixes: str) -> None:
    for key in [k for k in _CACHE if any(k.startswith(p) for p in prefixes)]:
        _CACHE.pop(key, None)


def credentials() -> tuple[str, str]:
    return (os.environ.get("NUMERAI_PUBLIC_ID", "").strip(),
            os.environ.get("NUMERAI_SECRET_KEY", "").strip())


def has_auth() -> bool:
    pub, sec = credentials()
    return bool(pub and sec)


def upload_enabled() -> bool:
    return has_auth()


def _api():
    import numerapi

    kwargs: Dict[str, Any] = {"verbosity": "error"}
    pub, sec = credentials()
    if pub and sec:
        kwargs.update(public_id=pub, secret_key=sec)
    return numerapi.NumerAPI(**kwargs)


def _jsonable(value):
    """numerapi returns Decimal/date objects; normalise for JSON."""
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc).isoformat()
    if isinstance(value, (int, float, str, bool)) or value is None:
        return value
    try:
        return float(value)
    except (TypeError, ValueError):
        return str(value)


def _iso(value) -> Optional[str]:
    if not value:
        return None
    return str(value).replace(" ", "T").replace("+00:00", "Z")


def _parse_time(value) -> Optional[datetime]:
    if not value:
        return None
    try:
        text = str(value).replace("Z", "+00:00").replace(" ", "T")
        dt = datetime.fromisoformat(text)
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except (TypeError, ValueError):
        return None


def _num(value) -> Optional[float]:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) or math.isinf(f) else f


# ---------------------------------------------------------------------------
# Numerai live state
# ---------------------------------------------------------------------------

ROUND_QUERY = """
query($n: Int!) {
  rounds(tournament: 8, number: $n) {
    number
    openTime
    closeTime
    resolveTime
    scoreTime
  }
}
"""


def _round():
    api = _api()
    number = int(api.get_current_round())
    info = api.raw_query(ROUND_QUERY, {"n": number})["data"]["rounds"][0]
    close = _parse_time(info["closeTime"]) or datetime.now(timezone.utc)
    now = datetime.now(timezone.utc)
    return {
        "round": number,
        "open_time": info["openTime"],
        "close_time": info["closeTime"],
        "resolve_time": info["resolveTime"],
        "score_time": info["scoreTime"],
        "seconds_to_close": max(0, int((close - now).total_seconds())),
        "open": now < close,
    }


@app.get("/api/round")
def round_info() -> JSONResponse:
    try:
        data = cached("round", 120, _round)
    except Exception as exc:  # network or schema drift
        return JSONResponse({"error": str(exc)[:300]}, status_code=502)
    return JSONResponse(data)


# ---------------------------------------------------------------------------
# Config / health
# ---------------------------------------------------------------------------

@app.get("/api/config")
def config() -> JSONResponse:
    return JSONResponse({
        "username": USERNAME or None,
        "model_id": MODEL_ID,
        "models": [dict(m) for m in MODELS],
        "authenticated": has_auth(),
        "upload_enabled": upload_enabled(),
        "upload_token_required": bool(os.environ.get("GL_UPLOAD_TOKEN")),
        "phantom_dir": str(PHANTOM),
        "submissions_dir": str(SUBMISSIONS),
        "data_dir": str(DATA_ROOT),
        "data_dir_present": DATA_ROOT.exists(),
    })


@app.get("/api/health")
def health() -> JSONResponse:
    return JSONResponse({
        "status": "ok",
        "version": app.version,
        "uptime_s": round(time.time() - STARTED, 1),
        "authenticated": has_auth(),
        "code_dir": str(CODE_DIR),
        "results": (_results_path() or Path("none")).name,
        "submissions": len(_submission_files()),
        "data_dir_present": DATA_ROOT.exists(),
    })


# ---------------------------------------------------------------------------
# Model evidence
# ---------------------------------------------------------------------------

def _results_path() -> Optional[Path]:
    for name in ("numerai_retrain_results.json", "numerai_v6_eval_results.json"):
        path = CODE_DIR / name
        if path.exists():
            return path
    return None


def _adaptive_summary() -> Optional[Dict[str, Any]]:
    """Walk-forward readout comparison, if the eval has been run."""
    path = CODE_DIR / "numerai_online_results.json"
    if not path.exists():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    out = {"config": {k: raw.get(k) for k in
                      ("tag", "window_eras", "alpha_mode", "era_norm",
                       "clip", "alpha")}}
    for key in ("full", "recent_from_2026_02"):
        block = raw.get(key, {})
        out[key] = {name: {m: block[name].get(m) for m in
                           ("mean", "sharpe", "hit_rate", "n_eras")}
                    for name in block}
    return out


@app.get("/api/model")
def model() -> JSONResponse:
    path = _results_path()
    if path is None:
        raise HTTPException(404, "no results JSON in the code directory")

    raw = json.loads(path.read_text(encoding="utf-8"))
    score = raw.get("ghost_lattice", {}).get("scores", raw.get("ghost_lattice", {}))
    blocks = raw.get("blocks") or []

    per_era: List[Dict[str, Any]] = []
    if raw.get("per_era"):
        per_era = [{"date": r["date"], "n": r.get("n"),
                    "gl": r.get("Ghost-Lattice"),
                    "ridge": r.get("ridge (raw features)")}
                   for r in raw["per_era"]]
    else:
        corr = score.get("era_corr", [])
        dates = [r["date"] for r in
                 raw.get("prediction_overlap", {}).get("per_era", [])]
        per_era = [{"date": dates[i] if i < len(dates) else f"era {i + 1}",
                    "n": None, "gl": c, "ridge": None}
                   for i, c in enumerate(corr)]

    deploy = raw.get("deploy") or {}
    meta = {}
    state = deploy.get("state_dir")
    if state and (Path(state) / "model.json").exists():
        meta = json.loads((Path(state) / "model.json").read_text(
            encoding="utf-8")).get("meta", {})

    baselines = {}
    for name, entry in (raw.get("baselines") or {}).items():
        s = entry.get("scores", {})
        baselines[name] = {k: s.get(k) for k in
                           ("mean", "std", "sharpe", "pearson", "n_eras")}

    return JSONResponse({
        "adaptive": _adaptive_summary(),
        "source": path.name,
        "model": raw.get("model"),
        "snapshot_vintage": raw.get("snapshot_vintage"),
        "features": raw.get("features"),
        "target": raw.get("target"),
        "schedule": raw.get("schedule"),
        "alpha": raw.get("alpha"),
        "scores": {k: score.get(k) for k in
                   ("mean", "std", "sharpe", "pearson", "n_eras")},
        "baselines": baselines,
        "blocks": blocks,
        "per_era": per_era,
        "deploy": deploy,
        "model_meta": meta,
        "runtime_s": raw.get("runtime_s"),
    })


@app.get("/api/backtest")
def backtest() -> JSONResponse:
    """Gap-17 walk-forward backtest of the phantom tree and ridge baselines."""
    path = PHANTOM / "numerai_v6_complex_tree_test.json"
    if not path.exists():
        raise HTTPException(404, "complex tree backtest JSON not found")

    raw = json.loads(path.read_text(encoding="utf-8"))
    setup = raw.get("setup") or {}
    summary = raw.get("summary") or {}

    def slim(e: Dict[str, Any]) -> Dict[str, Any]:
        return {k: e.get(k) for k in
                ("key", "corr", "median", "fnc", "sharpe", "min_fold", "pos", "folds")}

    trees = sorted((slim(e) for e in summary.get("complex_tree") or []),
                   key=lambda e: e.get("corr") or 0, reverse=True)
    base = sorted((slim(e) for e in summary.get("baselines") or []),
                  key=lambda e: e.get("corr") or 0, reverse=True)

    folds = [f.get("test_eras") or [] for f in setup.get("folds") or []]
    best_cfg = (trees[0]["key"] or [None])[0] if trees and trees[0].get("key") else None

    def rows(entries, **want):
        out = [r for r in entries
               if all(r.get(k) == v for k, v in want.items())]
        out.sort(key=lambda r: r.get("fold", 0))
        return out

    tree_rows = rows(raw.get("complex_tree") or [], cfg=best_cfg)
    star_rows = rows(raw.get("baselines") or [], model="starlabxai", cap=40, alpha=1000.0)
    live_rows = rows(raw.get("baselines") or [], model="phantom_ridge", cap=40, alpha=1000.0)

    first = folds[0][0] if folds and folds[0] else None
    last = folds[-1][-1] if folds and folds[-1] else None
    return JSONResponse({
        "source": path.name,
        "setup": {
            "gap": setup.get("gap"),
            "train_span": setup.get("train_span"),
            "features": setup.get("features"),
            "pool_cap": setup.get("pool_cap"),
            "pool_shape": setup.get("pool_shape"),
            "n_folds": len(folds),
            "test_span": [first, last] if first and last else None,
        },
        "tree": trees[0] if trees else None,
        "baselines": base,
        "chart": {
            "labels": [eras[0] if eras else str(i + 1)
                       for i, eras in enumerate(folds)],
            "tree": [r.get("corr") for r in tree_rows],
            "starlabxai": [r.get("corr") for r in star_rows],
            "phantom_live": [r.get("corr") for r in live_rows],
        },
    })


# ---------------------------------------------------------------------------
# Account
# ---------------------------------------------------------------------------

def _account() -> Optional[Dict[str, Any]]:
    if not has_auth():
        return None
    return cached("account", 120, lambda: _jsonable(_api().get_account()))


def _github_json(path: str) -> Any:
    url = f"https://api.github.com/repos/{GITHUB_REPO}/{path}"
    req = urllib.request.Request(url, headers={
        "Accept": "application/vnd.github+json",
        "User-Agent": "ghost-lattice-deck",
    })
    if GITHUB_TOKEN:
        req.add_header("Authorization", f"Bearer {GITHUB_TOKEN}")
    with urllib.request.urlopen(req, timeout=8) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _workflow_runs() -> List[Dict[str, Any]]:
    """Latest run of each scheduled workflow, straight from GitHub."""
    out: List[Dict[str, Any]] = []
    for wf in WORKFLOWS:
        row: Dict[str, Any] = dict(wf)
        try:
            data = _github_json(
                f"actions/workflows/{wf['file']}/runs?per_page=1")
            runs = data.get("workflow_runs") or []
            if runs:
                run = runs[0]
                row.update({
                    "status": run.get("status"),
                    "conclusion": run.get("conclusion"),
                    "started_at": run.get("run_started_at"),
                    "updated_at": run.get("updated_at"),
                    "event": run.get("event"),
                    "number": run.get("run_number"),
                    "html_url": run.get("html_url"),
                })
            else:
                row["error"] = "workflow has no runs"
        except Exception as exc:  # network, rate limit, private repo
            row["error"] = str(exc)[:200]
        out.append(row)
    return out


@app.get("/api/workflows")
def workflows() -> JSONResponse:
    try:
        runs = cached("workflows", 60, _workflow_runs)
    except Exception as exc:
        return JSONResponse({"error": str(exc)[:300], "repo": GITHUB_REPO},
                            status_code=502)
    return JSONResponse({"repo": GITHUB_REPO,
                         "failing": [r["name"] for r in runs
                                     if r.get("conclusion") == "failure"
                                     or r.get("error")],
                         "workflows": runs})


@app.get("/api/overview")
def overview() -> JSONResponse:
    out: Dict[str, Any] = {
        "username": USERNAME or None,
        "model_id": MODEL_ID,
        "authenticated": has_auth(),
        "repo": GITHUB_REPO,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "errors": {},
    }

    acct = None
    try:
        acct = _account()
    except Exception as exc:
        out["errors"]["account"] = str(exc)[:240]
    if acct:
        out["account"] = {
            "id": acct.get("id"),
            "email": acct.get("email"),
            "inserted_at": acct.get("insertedAt"),
            "available_nmr": _num(acct.get("availableNmr")),
            "mfa_enabled": acct.get("mfaEnabled"),
            "api_tokens": [
                {"name": t.get("name"), "public_id": t.get("public_id"),
                 "scopes": t.get("scopes")}
                for t in (acct.get("apiTokens") or [])
            ],
            "models": [
                {
                    "id": m.get("id"),
                    "name": m.get("name"),
                    "submissions": m.get("submissions") or [],
                }
                for m in (acct.get("models") or [])
            ],
        }

    if has_auth():
        api = _api()
        for key, fn in (
            ("stake", lambda: api.stake_get(USERNAME)),
            ("pending_payouts", lambda: api.pending_model_payouts(8)),
            ("wallet", lambda: api.wallet_transactions()),
            ("model_names", lambda: api.models_of_account(USERNAME)),
        ):
            try:
                out[key] = _jsonable(cached(key, 180, fn))
            except Exception as exc:
                out["errors"][key] = str(exc)[:240]

    try:
        runs = cached("workflows", 60, _workflow_runs)
        out["workflows"] = runs
        out["workflows_failing"] = [r["name"] for r in runs
                                    if r.get("conclusion") == "failure"
                                    or r.get("error")]
    except Exception as exc:
        out["errors"]["workflows"] = str(exc)[:240]

    try:
        out["round"] = cached("round", 120, _round)
    except Exception as exc:
        out["errors"]["round"] = str(exc)[:240]

    # Account leaderboard row (rank, 1y return, stake share).
    if USERNAME:
        try:
            rows = cached("acct_lb", 600,
                          lambda: _jsonable(_api().get_account_leaderboard(limit=500)))
            out["account_row"] = next(
                (r for r in rows
                 if str(r.get("username", "")).lower() == USERNAME.lower()), None)
            out["account_leaderboard_size"] = len(rows)
        except Exception as exc:
            out["errors"]["account_leaderboard"] = str(exc)[:240]

    return JSONResponse(out)


# ---------------------------------------------------------------------------
# Rounds + score configurations
# ---------------------------------------------------------------------------

CONFIG_FIELDS = (
    "displayName", "name", "isPayout", "isCanonScore", "maxMultiplier",
    "minMultiplier", "defaultMultiplier", "totalScoreDays", "universe",
    "scoringStart", "scoringEnd", "returnsLagDays", "dataDelayDays",
    "stakeThreshold", "clipThreshold", "version",
)


def _slim_config(c: Dict[str, Any]) -> Dict[str, Any]:
    return {k: _jsonable(c.get(k)) for k in CONFIG_FIELDS}


def _round_status(r: Dict[str, Any], now: datetime) -> str:
    if r.get("resolvedGeneral"):
        return "resolved"
    opened = _parse_time(r.get("openTime"))
    close_stake = _parse_time(r.get("closeStakingTime"))
    close = _parse_time(r.get("closeTime"))
    if opened and now < opened:
        return "upcoming"
    if close_stake and now < close_stake:
        return "open"
    if close and now < close:
        return "staking_closed"
    return "scoring"


def _submission_log() -> List[Dict[str, Any]]:
    path = SUBMISSIONS / "submission_log.json"
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    return data.get("submissions") or []


def _log_files_by_round() -> Dict[str, Dict[int, Dict[str, Any]]]:
    out: Dict[str, Dict[int, Dict[str, Any]]] = {m["key"]: {} for m in MODELS}
    for row in _submission_log():
        key = str(row.get("model") or "").strip()
        if key not in out:
            continue
        try:
            number = int(row.get("round") or 0)
        except (TypeError, ValueError):
            continue
        if not number:
            continue
        out[key][number] = {
            "filename": row.get("file"),
            "round": number,
            "model": key,
            "submission_id": row.get("submission_id"),
            "live_era": row.get("live_era"),
            "source": "log",
        }
    return out


def _all_submission_files_by_round() -> Dict[str, Dict[int, Dict[str, Any]]]:
    out: Dict[str, Dict[int, Dict[str, Any]]] = {m["key"]: {} for m in MODELS}
    api = _api()
    for m in MODELS:
        try:
            rows = api.get_submission_filenames(8, model_id=m["model_id"])
        except Exception:
            rows = []
        for r in rows or []:
            n = int(r.get("round_num") or 0)
            if n:
                out[m["key"]][n] = {
                    "filename": r.get("filename"),
                    "round": n,
                    "model": m["key"],
                    "source": "numerai",
                }
    # The local submission log knows our uploads even before Numerai's
    # filename list refreshes.
    log = _log_files_by_round()
    for key, rounds in log.items():
        for n, entry in rounds.items():
            base = out[key].get(n) or {}
            merged = {**base, **entry}
            if base.get("filename"):
                merged["numerai_filename"] = base["filename"]
            # Our own log names the fresh upload; Numerai's filename list lags
            # behind and still shows the previous round's file for a while.
            if not entry.get("filename") or "reused" in str(entry.get("filename")):
                if base.get("filename"):
                    merged["filename"] = base["filename"]
            out[key][n] = merged
    return out


def _latest_metrics_by_round(rows: List[Dict[str, Any]]) -> Dict[int, Dict[str, Any]]:
    out: Dict[int, Dict[str, Any]] = {}
    for r in rows:
        n = int(r.get("roundNumber") or 0)
        value = _num(r.get("value"))
        if not n or value is None:
            continue
        out.setdefault(n, {})[str(r.get("displayName"))] = {
            "value": value,
            "percentile": _num(r.get("percentile")),
            "day": r.get("day"),
            "date": _iso(r.get("date")),
            "submission_id": r.get("submissionId"),
        }
    return out


def _models_summary(number: int) -> List[Dict[str, Any]]:
    all_files = cached("files_by_round", 180, _all_submission_files_by_round)
    out: List[Dict[str, Any]] = []
    for m in MODELS:
        key = m["key"]
        entry: Dict[str, Any] = {
            "key": key,
            "name": m["name"],
            "model_id": m["model_id"],
            "architecture": m["architecture"],
            "file": (all_files.get(key) or {}).get(number),
            "scores": [],
            "submitted": bool((all_files.get(key) or {}).get(number)),
        }
        try:
            rows = _model_scores(m["model_id"])
        except Exception:
            rows = []
        latest: Dict[str, Dict[str, Any]] = {}
        for r in rows:
            if int(r.get("roundNumber") or 0) == number:
                value = _num(r.get("value"))
                if value is not None:
                    latest[str(r.get("displayName"))] = {
                        "field": str(r.get("displayName")),
                        "value": value,
                        "percentile": _num(r.get("percentile")),
                        "day": r.get("day"),
                        "date": _iso(r.get("date")),
                        "submission_id": r.get("submissionId"),
                    }
        entry["scores"] = [latest[k] for k in sorted(latest)]
        entry["submitted"] = entry["submitted"] or bool(latest)
        out.append(entry)
    return out


@app.get("/api/rounds")
def rounds(limit: int = Query(14, ge=1, le=40)) -> JSONResponse:
    try:
        raw = cached(f"rounds:{limit}", 180,
                     lambda: _jsonable(_api().list_rounds(limit=limit)))
    except Exception as exc:
        return JSONResponse({"error": str(exc)[:300], "rounds": []},
                            status_code=502)

    now = datetime.now(timezone.utc)
    try:
        files = cached("files_by_round", 180, _all_submission_files_by_round)
    except Exception:
        files = {}

    # Round-level score metadata comes from our own submission rows.
    meta_by_round: Dict[int, Dict[str, Any]] = {}
    scores_by_model: Dict[str, Dict[int, Dict[str, Any]]] = {}
    for m in MODELS:
        try:
            rows = _model_scores(m["model_id"])
        except Exception:
            rows = []
        scores_by_model[m["key"]] = _latest_metrics_by_round(rows)
        for row in rows:
            n = int(row.get("roundNumber") or 0)
            entry = meta_by_round.setdefault(n, {"score_time": None})
            if row.get("roundScoreTime"):
                entry["score_time"] = row["roundScoreTime"]

    current = {}
    try:
        current = cached("round", 120, _round)
    except Exception:
        current = {}

    out = []
    for r in raw:
        number = int(r.get("number") or 0)
        entry = {
            "number": number,
            "open_time": _iso(r.get("openTime")),
            "close_staking_time": _iso(r.get("closeStakingTime")),
            "close_time": _iso(r.get("closeTime")),
            "resolve_time": _iso(r.get("resolveTime")),
            "score_time": _iso((meta_by_round.get(number) or {}).get("score_time")),
            "data_datestamp": r.get("dataDatestamp"),
            "resolved": bool(r.get("resolvedGeneral")),
            "status": _round_status(r, now),
            "configs": [_slim_config(c) for c in (r.get("roundScoreConfigs") or [])],
            "submission": (files.get("starlabxai") or {}).get(number),
            "submissions": {
                m["key"]: (files.get(m["key"]) or {}).get(number)
                for m in MODELS
            },
            "scores_by_model": {
                m["key"]: (scores_by_model.get(m["key"]) or {}).get(number) or {}
                for m in MODELS
            },
        }
        if entry["score_time"] is None and number == current.get("round"):
            entry["score_time"] = _iso(current.get("score_time"))
        out.append(entry)

    return JSONResponse({
        "rounds": out,
        "current": int(out[0]["number"]) if out else None,
        "fetched_at": now.isoformat(),
    })


# ---------------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------------

def _all_scores_raw(model_id: Optional[str] = None) -> List[Dict[str, Any]]:
    return _jsonable(_api().submission_scores(model_id or MODEL_ID) or [])


def _model_scores(model_id: str) -> List[Dict[str, Any]]:
    return cached(f"all_scores:{model_id}", 180,
                  lambda: _all_scores_raw(model_id))


def _scores_payload(number: Optional[int] = None,
                    live: bool = False,
                    model_id: Optional[str] = None) -> Dict[str, Any]:
    mid = model_id or MODEL_ID
    # Live readers poll; keep their view fresh without hammering Numerai.
    ttl = 25 if live else 180
    return cached(f"scores:{mid}:{number}", ttl,
                  lambda: _scores_payload_uncached(number, mid))


def _scores_payload_uncached(number: Optional[int],
                             model_id: Optional[str] = None) -> Dict[str, Any]:
    api = _api()
    model_id = model_id or MODEL_ID
    model = next((m for m in MODELS if m["model_id"] == model_id), MODELS[0])
    rows = _model_scores(model_id)
    all_files = cached("files_by_round", 180, _all_submission_files_by_round)
    model_files = all_files.get(model["key"]) or {}

    rounds_seen = sorted({int(r.get("roundNumber") or 0) for r in rows
                          if r.get("roundNumber")})
    if number is None:
        number = max(
            set(rounds_seen)
            | set(model_files)
            | {int(r.get("round_num") or 0)
               for r in (api.get_submission_filenames(8, model_id=model_id) or [])}
        )
    number = int(number)

    mine = [r for r in rows if int(r.get("roundNumber") or 0) == number]
    by_metric: Dict[str, List[Dict[str, Any]]] = {}
    for r in mine:
        name = str(r.get("displayName"))
        by_metric.setdefault(name, []).append({
            "date": _iso(r.get("date")),
            "day": r.get("day"),
            "value": _num(r.get("value")),
            "percentile": _num(r.get("percentile")),
            "resolved": r.get("resolved"),
            "submission_id": r.get("submissionId"),
        })
    for series in by_metric.values():
        series.sort(key=lambda x: (x["date"] or "", x["day"] or 0))

    latest = {}
    for name, series in by_metric.items():
        with_value = [s for s in series if s["value"] is not None]
        if with_value:
            latest[name] = with_value[-1]

    configs: List[Dict[str, Any]] = []
    listing: Dict[str, Any] = {}
    try:
        for r in cached("rounds:40", 180, lambda: _jsonable(api.list_rounds(limit=40))):
            if int(r.get("number") or 0) == number:
                listing = r
                configs = [_slim_config(c) for c in (r.get("roundScoreConfigs") or [])]
                break
    except Exception:
        pass

    canon_cfgs = [c for c in configs if c.get("isCanonScore")]
    canon_names = [c["displayName"] for c in canon_cfgs]
    canon_days = {}
    for name in canon_names:
        days = [s["day"] for s in by_metric.get(name, [])
                if s["value"] is not None and s["day"] is not None]
        if days:
            canon_days[name] = max(days)
    canon_starts = [c.get("scoringStart") for c in canon_cfgs if c.get("scoringStart")]

    round_meta = next((r for r in mine if r.get("roundScoreTime")), None) or {}
    close = _parse_time(listing.get("closeTime")) or _parse_time(
        round_meta.get("roundCloseTime"))
    score_time = _iso(round_meta.get("roundScoreTime"))
    if score_time is None:
        try:
            cur = cached("round", 120, _round)
            if int(cur.get("round") or 0) == number:
                score_time = _iso(cur.get("score_time"))
        except Exception:
            pass

    return {
        "model": model_id,
        "model_key": model["key"],
        "model_name": model["name"],
        "models": _models_summary(number),
        "round": number,
        "closed": bool(close and datetime.now(timezone.utc) >= close),
        "round_resolved": bool(listing.get("resolvedGeneral")) if listing else None,
        "close_time": _iso(listing.get("closeTime") or round_meta.get("roundCloseTime")),
        "score_time": score_time,
        "resolve_time": _iso(listing.get("resolveTime") or round_meta.get("roundResolveTime")),
        "close_staking_time": _iso(listing.get("closeStakingTime")),
        "data_datestamp": listing.get("dataDatestamp"),
        "status": _round_status(listing, datetime.now(timezone.utc)) if listing else None,
        "checked_utc": datetime.now(timezone.utc).isoformat(),
        "scores": [
            {
                "field": name,
                "value": latest[name]["value"],
                "percentile": latest[name]["percentile"],
                "date": latest[name]["date"],
                "day": latest[name]["day"],
            }
            for name in sorted(latest)
        ],
        "daily_scores": [r for r in mine[-40:]],
        "series": by_metric,
        "configs": configs,
        "canon": {
            "metrics": canon_names,
            "printed": [n for n in canon_names if n in canon_days],
            "days": canon_days,
            "total_days": max([int(c.get("totalScoreDays") or 0)
                               for c in canon_cfgs] or [0]),
            "start": min(canon_starts) if canon_starts else None,
            "end": max([c.get("scoringEnd") for c in canon_cfgs
                        if c.get("scoringEnd")] or [None]) if canon_cfgs else None,
        },
    }


@app.get("/api/scores")
def scores(round: Optional[int] = Query(None),
           live: bool = Query(False),
           model: Optional[str] = Query(None)) -> JSONResponse:
    try:
        chosen = _model_by_key(model)
        model_id = chosen["model_id"] if chosen else MODEL_ID
        return JSONResponse(_scores_payload(round, live=live, model_id=model_id))
    except Exception as exc:  # network / auth / schema drift
        return JSONResponse({"error": str(exc)[:400]}, status_code=502)


@app.get("/api/score-series")
def score_series(round: int = Query(...)) -> JSONResponse:
    try:
        return JSONResponse(_scores_payload(round))
    except Exception as exc:
        return JSONResponse({"error": str(exc)[:400]}, status_code=502)


# ---------------------------------------------------------------------------
# Orthogonality / similarity
# ---------------------------------------------------------------------------

def _quantiles(values: List[float], qs=(0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)):
    vals = sorted(v for v in values if v is not None)
    if not vals:
        return {}
    out = {}
    for q in qs:
        idx = min(len(vals) - 1, max(0, int(round(q * (len(vals) - 1)))))
        out[f"p{int(q * 100)}"] = round(vals[idx], 6)
    return out


@app.get("/api/validation-orthogonality")
def validation_orthogonality() -> JSONResponse:
    """Per-era similarity to published validation reference predictions.

    This is a prebuilt artifact (see validation_orthogonality.py) because it
    requires a model pass over validation eras. Serving it keeps the public
    deck fast and works without the Numerai data snapshots.
    """
    if not VAL_ORTHO.exists():
        return JSONResponse({
            "error": "validation orthogonality artifact not built",
            "hint": "python dashboard/validation_orthogonality.py --force",
        }, status_code=404)
    try:
        return JSONResponse(json.loads(VAL_ORTHO.read_text(encoding="utf-8")))
    except Exception as exc:
        return JSONResponse({"error": str(exc)[:300]}, status_code=500)


@app.get("/api/canon-print")
def canon_print() -> JSONResponse:
    """First canon print per round, from the committed archive.

    The Scores panel can poll Numerai while it is open, but the moment a canon
    value first appears is normally missed. track_canon.py records it, and a
    scheduled workflow commits the artifact, so this endpoint can serve it with
    no Numerai key and no open tab.
    """
    if not CANON_PRINTS.exists():
        return JSONResponse({
            "error": "canon print archive not built",
            "hint": "python dashboard/track_canon.py",
        }, status_code=404)
    try:
        return JSONResponse(json.loads(CANON_PRINTS.read_text(encoding="utf-8")))
    except Exception as exc:
        return JSONResponse({"error": str(exc)[:300]}, status_code=500)


@app.get("/api/orthogonality")
def orthogonality() -> JSONResponse:
    out: Dict[str, Any] = {
        "checked_utc": datetime.now(timezone.utc).isoformat(),
        "notes": [
            "Numerai publishes no per-model prediction vectors, so pairwise "
            "model-to-model orthogonality cannot be measured. These are the "
            "only real reference points: the stake-weighted meta model, the "
            "Jupiter benchmark model, and the round example predictions.",
            "Low similarity is necessary but not sufficient for MMC. It only "
            "pays when the differing signal is also correlated with the target.",
        ],
    }

    # Our diagnostics from the most recent round that has values.
    try:
        rows = cached("all_scores:ortho", 180, _all_scores_raw)
        by_round: Dict[int, List[Dict[str, Any]]] = {}
        for r in rows:
            by_round.setdefault(int(r.get("roundNumber") or 0), []).append(r)
        for number in sorted(by_round, reverse=True):
            latest = {}
            for r in by_round[number]:
                if _num(r.get("value")) is not None:
                    latest[str(r.get("displayName"))] = r
            if "corr_w_meta_model" in latest or "cwbm" in latest:
                out["round"] = number
                out["meta"] = {
                    "name": "corr_w_meta_model",
                    "value": _num(latest.get("corr_w_meta_model", {}).get("value")),
                    "percentile": _num(latest.get("corr_w_meta_model", {}).get("percentile")),
                }
                out["benchmark"] = {
                    "name": "cwbm",
                    "value": _num(latest.get("cwbm", {}).get("value")),
                    "percentile": _num(latest.get("cwbm", {}).get("percentile")),
                }
                out["metrics"] = {
                    name: {"value": _num(r.get("value")),
                           "percentile": _num(r.get("percentile")),
                           "date": _iso(r.get("date")),
                           "day": r.get("day")}
                    for name, r in sorted(latest.items())
                }
                break
    except Exception as exc:
        out["errors"] = {"scores": str(exc)[:240]}

    # Our latest exported predictions vs the round example predictions.
    files = _submission_files()
    if files:
        meta_path = files[0].with_name(files[0].stem + "_meta.json")
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                checks = meta.get("checks") or {}
                out["example"] = {
                    "name": "example_predictions",
                    "value": _num(checks.get("signal_correlation_to_example")),
                    "round": meta.get("round"),
                    "live_era": meta.get("live_era"),
                    "file": files[0].name,
                }
                out["submission_meta"] = meta
            except Exception:
                pass

    # Peer distribution from the public leaderboard.
    try:
        rows = cached("lb:500", 300,
                      lambda: _jsonable(_api().get_leaderboard(limit=500)))
        mmc = [_num(r.get("mmcRep")) for r in rows]
        corj = [_num(r.get("corj60Rep")) for r in rows]
        corr20 = [_num(r.get("corr20V2Rep")) for r in rows]
        out["peers"] = {
            "count": len(rows),
            "mmc_quantiles": _quantiles([v for v in mmc if v is not None]),
            "corj60_quantiles": _quantiles([v for v in corj if v is not None]),
            "corr20_quantiles": _quantiles([v for v in corr20 if v is not None]),
            "scatter": [
                {
                    "username": r.get("username"),
                    "rank": r.get("rank"),
                    "stake": _num(r.get("nmrStaked")),
                    "mmc": _num(r.get("mmcRep")),
                    "corj60": _num(r.get("corj60Rep")),
                    "return52w": _num(r.get("return_52_weeks")),
                    "return13w": _num(r.get("return_13_weeks")),
                }
                for r in rows
            ],
        }
    except Exception as exc:
        out["errors"] = {**(out.get("errors") or {}), "leaderboard": str(exc)[:240]}

    for key in ("meta", "benchmark", "example"):
        entry = out.get(key)
        if entry and entry.get("value") is not None:
            entry["dissimilarity"] = round(1 - abs(entry["value"]), 6)

    return JSONResponse(out)


# ---------------------------------------------------------------------------
# Submissions on disk
# ---------------------------------------------------------------------------

def _submission_files() -> List[Path]:
    if not SUBMISSIONS.exists():
        return []
    return sorted(SUBMISSIONS.glob("*.csv"),
                  key=lambda p: p.stat().st_mtime, reverse=True)


def _scan_csv(path: Path) -> Dict[str, Any]:
    signals: List[tuple[str, float]] = []
    with path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            try:
                signals.append((row["numerai_ticker"], float(row["signal"])))
            except (KeyError, TypeError, ValueError):
                continue
    meta = {}
    meta_path = path.with_name(path.stem + "_meta.json")
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            meta = {}
    if not signals:
        return {"file": path.name, "rows": 0, "meta": meta}
    values = [v for _, v in signals]
    top = sorted(signals, key=lambda t: t[1], reverse=True)[:12]
    bottom = sorted(signals, key=lambda t: t[1])[:12]
    return {
        "file": path.name,
        "round": path.stem.split("round")[-1].lstrip("_") or path.stem,
        "rows": len(values),
        "signal_min": min(values),
        "signal_max": max(values),
        "signal_mean": sum(values) / len(values),
        "top": [{"ticker": t, "signal": round(v, 6)} for t, v in top],
        "bottom": [{"ticker": t, "signal": round(v, 6)} for t, v in bottom],
        "modified_at": datetime.fromtimestamp(
            path.stat().st_mtime, timezone.utc).isoformat(),
        "meta": meta,
    }


@app.get("/api/submissions")
def submissions() -> JSONResponse:
    return JSONResponse({"files": [_scan_csv(p) for p in _submission_files()]})


@app.get("/api/signal")
def signal(file: Optional[str] = None) -> JSONResponse:
    target = _resolve_submission(file)
    if target is None:
        raise HTTPException(404, "no submission CSVs exported yet")

    buckets = [0] * 20
    with target.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            try:
                v = float(row["signal"])
            except (KeyError, TypeError, ValueError):
                continue
            buckets[min(19, max(0, int(v * 20)))] += 1
    return JSONResponse({"file": target.name, "histogram": buckets,
                         "bucket_width": 1 / 20})


def _resolve_submission(file: Optional[str]) -> Optional[Path]:
    files = _submission_files()
    if not files:
        return None
    if not file:
        return files[0]
    target = (SUBMISSIONS / Path(file).name)
    return target if target in files else None


# ---------------------------------------------------------------------------
# Predictions: CSV + live feature exposures
# ---------------------------------------------------------------------------

def _feature_frame(tickers: List[str]):
    """Read the live snapshot's feature matrix for these tickers."""
    import numpy as np
    import pyarrow.parquet as pq

    path = DATA_ROOT / "live.parquet"
    if not path.exists():
        return None, None, None

    pf = pq.ParquetFile(path)
    names = pf.schema_arrow.names
    features = [n for n in names if n.startswith("feature_")]
    if not features:
        return None, None, None

    table = pf.read(columns=["numerai_ticker"] + features)
    frame = table.to_pandas().drop_duplicates("numerai_ticker")
    frame = frame.set_index("numerai_ticker").reindex(tickers)
    # `feature_country` and friends are categorical strings; keep numerics only.
    numeric = frame.select_dtypes(include=["number"])
    features = list(numeric.columns)
    X = numeric.to_numpy(dtype="float32")
    return features, X, numeric


def _snapshot_loadings(path: Path) -> Optional[Dict[str, Any]]:
    """Archived exposure loadings for a submission, shipped with the deck."""
    if not FEATURE_SNAPSHOT.exists():
        return None
    try:
        data = json.loads(FEATURE_SNAPSHOT.read_text(encoding="utf-8"))
        return data.get("files", {}).get(path.name)
    except Exception:
        return None


def _predictions_payload(file: Optional[str]) -> Dict[str, Any]:
    path = _resolve_submission(file)
    if path is None:
        return {"error": "no matching submission CSV", "file": file}

    key = f"pred:{path.name}:{int(path.stat().st_mtime)}"
    if key in _CACHE and time.time() - _CACHE[key][0] < 300:
        return _CACHE[key][1]

    import numpy as np

    tickers: List[str] = []
    values: List[float] = []
    with path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            try:
                tickers.append(row["numerai_ticker"])
                values.append(float(row["signal"]))
            except (KeyError, TypeError, ValueError):
                continue
    if not values:
        return {"error": "no usable rows", "file": path.name}

    signal = np.asarray(values, dtype="float64")

    # 40-bin distribution.
    counts, edges = np.histogram(signal, bins=40, range=(0.0, 1.0))
    histogram = [{"x0": round(float(edges[i]), 4),
                  "x1": round(float(edges[i + 1]), 4),
                  "n": int(counts[i])} for i in range(40)]

    top_idx = np.argsort(-signal)[:15]
    bottom_idx = np.argsort(signal)[:15]

    # Feature exposures: Pearson correlation of signal vs each live feature.
    loadings: List[Dict[str, Any]] = []
    scatter = None
    feature_note = None
    exposure_source = None
    try:
        features, X, frame = _feature_frame(tickers)
        if features is not None and X is not None:
            s = signal - signal.mean()
            s_sd = signal.std() or 1.0
            mu = np.nanmean(X, axis=0)
            sd = np.nanstd(X, axis=0)
            sd[sd == 0] = np.nan
            centered = np.nan_to_num(X - mu, nan=0.0)
            corr = (centered.T @ s) / (len(signal) * sd * s_sd)
            corr = np.nan_to_num(corr, nan=0.0)

            order = np.argsort(-np.abs(corr))[:16]
            loadings = [
                {"feature": features[j], "corr": round(float(corr[j]), 5),
                 "coverage": round(float(np.isfinite(X[:, j]).mean()), 4)}
                for j in order
            ]

            # Two axes for the 3D cloud: the strongest exposure, then the
            # strongest one not collinear with it.
            first = int(order[0]) if len(order) else 0
            second = None
            for j in order[1:]:
                j = int(j)
                a, b = X[:, first], X[:, j]
                ok = np.isfinite(a) & np.isfinite(b)
                if ok.sum() < 100:
                    continue
                if abs(float(np.corrcoef(a[ok], b[ok])[0, 1])) < 0.7:
                    second = j
                    break
            if second is None:
                second = int(order[1]) if len(order) > 1 else first

            def axis(col):
                col = X[:, col]
                ok = np.isfinite(col)
                if not ok.any():
                    return [0.0] * len(col)
                lo, hi = np.nanpercentile(col, 1), np.nanpercentile(col, 99)
                span = (hi - lo) or 1.0
                out = np.clip((np.nan_to_num(col, nan=float(np.nanmean(col))) - lo) / span, 0, 1)
                return [round(float(v), 4) for v in out]

            scatter = {
                "x": [round(float((v - signal.min()) / ((signal.max() - signal.min()) or 1)), 4)
                      for v in signal],
                "y": axis(first),
                "z": axis(second),
                "axes": [features[first], features[second]],
                "tickers": tickers,
                "signal": [round(float(v), 4) for v in signal],
            }
            feature_note = f"{len(features)} live features, {int(np.isfinite(X).all(axis=1).sum())} complete rows"
    except Exception as exc:
        feature_note = f"feature join unavailable: {str(exc)[:180]}"

    # Deployed instances have no live parquet; use the shipped snapshot.
    if not loadings:
        archived = _snapshot_loadings(path)
        if archived:
            loadings = archived.get("loadings") or []
            feature_note = archived.get("note")
            exposure_source = "snapshot"
    elif loadings:
        exposure_source = "live"

    # Similarity to the round's example predictions, if we have them.
    example_corr = None
    example_path = DATA_ROOT / "live_example_preds.csv"
    if example_path.exists():
        try:
            by_ticker = {}
            with example_path.open(newline="", encoding="utf-8") as fh:
                reader = csv.DictReader(fh)
                col = "prediction" if "prediction" in (reader.fieldnames or []) else "signal"
                for row in reader:
                    by_ticker[row["numerai_ticker"]] = float(row[col])
            xs, ys = [], []
            for t, v in zip(tickers, values):
                if t in by_ticker:
                    xs.append(v)
                    ys.append(by_ticker[t])
            if len(xs) > 100:
                example_corr = round(float(np.corrcoef(xs, ys)[0, 1]), 6)
        except Exception:
            example_corr = None

    payload = {
        "file": path.name,
        "round": path.stem.split("round")[-1].lstrip("_") or path.stem,
        "rows": len(values),
        "stats": {
            "min": round(float(signal.min()), 6),
            "max": round(float(signal.max()), 6),
            "mean": round(float(signal.mean()), 6),
            "std": round(float(signal.std()), 6),
            "skew": round(float(((signal - signal.mean()) ** 3).mean()
                               / (signal.std() ** 3 or 1)), 4),
            "unique": int(len(np.unique(signal))),
            "example_corr": example_corr,
        },
        "histogram": histogram,
        "top": [{"ticker": tickers[i], "signal": round(float(signal[i]), 6)}
                for i in top_idx],
        "bottom": [{"ticker": tickers[i], "signal": round(float(signal[i]), 6)}
                   for i in bottom_idx],
        "loadings": loadings,
        "feature_note": feature_note,
        "exposure_source": exposure_source,
        "scatter": scatter,
        "meta": (json.loads((path.with_name(path.stem + "_meta.json")).read_text(
            encoding="utf-8")) if path.with_name(path.stem + "_meta.json").exists() else {}),
        "tickers": tickers,
        "signal": [round(float(v), 6) for v in signal],
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    _CACHE[key] = (time.time(), payload)
    return payload


@app.get("/api/predictions")
def predictions(file: Optional[str] = None) -> JSONResponse:
    try:
        return JSONResponse(_predictions_payload(file))
    except Exception as exc:
        return JSONResponse({"error": str(exc)[:400]}, status_code=500)


# ---------------------------------------------------------------------------
# Leaderboard
# ---------------------------------------------------------------------------

def _leaderboard(limit: int):
    api = _api()
    rows = api.get_leaderboard(limit=limit)
    return _jsonable(rows)


@app.get("/api/leaderboard")
def leaderboard(limit: int = Query(50, ge=1, le=500)) -> JSONResponse:
    username = USERNAME
    try:
        rows = cached(f"lb:{limit}", 300, lambda: _leaderboard(limit))
    except Exception as exc:
        return JSONResponse({"error": str(exc)[:300]}, status_code=502)

    ours = None
    if username:
        ours = next((r for r in rows
                     if str(r.get("username", "")).lower() == username.lower()),
                    None)
    return JSONResponse({
        "rows": rows,
        "our_row": ours,
        "username": username or None,
        "count": len(rows),
        "fetched_at": datetime.now(timezone.utc).isoformat(),
    })


# ---------------------------------------------------------------------------
# Upload + generate (guarded)
# ---------------------------------------------------------------------------

def _check_token(token: Optional[str]) -> Optional[JSONResponse]:
    if not upload_enabled():
        return JSONResponse({
            "error": "read-only deployment: NUMERAI_SECRET_KEY is not set. "
                     "Set it (and restart) to enable uploads, or run locally.",
            "hint": "The browser never receives the key; it stays server-side.",
        }, status_code=403)
    expected = os.environ.get("GL_UPLOAD_TOKEN", "").strip()
    if expected and token != expected:
        return JSONResponse({"error": "X-Ghost-Key missing or wrong"},
                            status_code=401)
    return None


def _validate_csv(path: Path) -> Dict[str, Any]:
    import numpy as np

    tickers: List[str] = []
    values: List[float] = []
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames or "numerai_ticker" not in reader.fieldnames \
                or "signal" not in reader.fieldnames:
            raise ValueError("CSV needs header `numerai_ticker,signal`")
        for row in reader:
            try:
                values.append(float(row["signal"]))
                tickers.append(row["numerai_ticker"])
            except (KeyError, TypeError, ValueError):
                raise ValueError(f"bad row in {path.name}")

    arr = np.asarray(values)
    if len(arr) < 1000:
        raise ValueError(f"only {len(arr)} rows; Numerai expects the full universe")
    if len(set(tickers)) != len(tickers):
        raise ValueError("duplicate numerai_ticker values")
    if not np.isfinite(arr).all():
        raise ValueError("non-finite signal values")
    if float(arr.std()) == 0:
        raise ValueError("all signals identical")
    if arr.min() < 0 or arr.max() > 1:
        raise ValueError(f"signal outside [0,1]: {arr.min()} .. {arr.max()}")

    return {"rows": len(arr), "unique": len(set(tickers)),
            "min": round(float(arr.min()), 8),
            "max": round(float(arr.max()), 8),
            "std": round(float(arr.std()), 8)}


@app.post("/api/upload")
def upload(payload: Dict[str, Any] = Body(...),
           x_ghost_key: Optional[str] = Header(None)) -> JSONResponse:
    denied = _check_token(x_ghost_key)
    if denied is not None:
        return denied

    name = str(payload.get("file") or "").strip()
    target = _resolve_submission(name)
    if target is None:
        return JSONResponse({"error": f"not found in submissions/: {name}"},
                            status_code=404)

    try:
        checks = _validate_csv(target)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    datestamp = payload.get("data_datestamp")
    if datestamp is None:
        meta = target.with_name(target.stem + "_meta.json")
        if meta.exists():
            try:
                era = json.loads(meta.read_text(encoding="utf-8")).get("live_era")
                if era:
                    datestamp = int(str(era).replace("-", ""))
            except Exception:
                datestamp = None

    try:
        submission_id = _api().upload_predictions(
            str(target), model_id=MODEL_ID,
            data_datestamp=int(datestamp) if datestamp else None)
    except Exception as exc:
        return JSONResponse({"error": str(exc)[:400]}, status_code=502)

    bust("account", "all_scores", "files_by_round", "lb:")
    return JSONResponse({
        "ok": True,
        "file": target.name,
        "submission_id": submission_id,
        "model_id": MODEL_ID,
        "data_datestamp": datestamp,
        "checks": checks,
        "uploaded_at": datetime.now(timezone.utc).isoformat(),
    })


JOBS: Dict[str, Dict[str, Any]] = {}


def _job_runner(job_id: str, cmd: List[str]) -> None:
    job = JOBS[job_id]
    job["status"] = "running"
    job["started_at"] = datetime.now(timezone.utc).isoformat()
    try:
        proc = subprocess.Popen(
            cmd, cwd=str(PHANTOM), stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, encoding="utf-8",
            errors="replace", bufsize=1)
        job["pid"] = proc.pid
        for line in proc.stdout or []:
            job["log"].append(line.rstrip())
            del job["log"][:-500]
        code = proc.wait()
        job["exit_code"] = code
        job["status"] = "done" if code == 0 else "failed"
    except Exception as exc:
        job["status"] = "failed"
        job["error"] = str(exc)[:400]
    finally:
        job["finished_at"] = datetime.now(timezone.utc).isoformat()


@app.post("/api/generate")
def generate(payload: Dict[str, Any] = Body(...),
             x_ghost_key: Optional[str] = Header(None)) -> JSONResponse:
    # Running the writer is compute + writes artifacts; keep it behind auth so
    # a public deployment cannot be used as a job runner.
    if not has_auth():
        return JSONResponse({
            "error": "read-only deployment: writing a submission needs the "
                     "writer's data on disk and NUMERAI credentials. Run the "
                     "deck locally for generation.",
        }, status_code=403)
    want_upload = bool(payload.get("upload"))
    if want_upload:
        denied = _check_token(x_ghost_key)
        if denied is not None:
            return denied

    round_no = payload.get("round")
    if round_no is None:
        try:
            round_no = cached("round", 120, _round)["round"]
        except Exception:
            return JSONResponse({"error": "cannot resolve current round"},
                                status_code=502)
    try:
        round_no = int(round_no)
    except (TypeError, ValueError):
        return JSONResponse({"error": "round must be an integer"}, status_code=400)

    script = PHANTOM / "write_live_submission.py"
    if not script.exists():
        return JSONResponse({"error": f"missing {script.name}"}, status_code=500)

    cmd = [sys.executable, str(script), "--round", str(round_no)]
    if payload.get("alpha") is not None:
        cmd += ["--alpha", str(payload["alpha"])]
    if payload.get("rows") is not None:
        cmd += ["--rows", str(payload["rows"])]
    if want_upload:
        cmd.append("--upload")

    job_id = uuid.uuid4().hex[:12]
    JOBS[job_id] = {
        "id": job_id, "status": "queued", "log": [],
        "cmd": cmd, "round": round_no, "upload": want_upload,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    threading.Thread(target=_job_runner, args=(job_id, cmd), daemon=True).start()
    return JSONResponse({"job_id": job_id, "status": "queued", "cmd": cmd})


@app.get("/api/jobs/{job_id}")
def job(job_id: str) -> JSONResponse:
    entry = JOBS.get(job_id)
    if entry is None:
        raise HTTPException(404, "unknown job")
    return JSONResponse(entry)


# ---------------------------------------------------------------------------
# Static site
# ---------------------------------------------------------------------------

@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0",
                port=int(os.environ.get("PORT", "8080")))
