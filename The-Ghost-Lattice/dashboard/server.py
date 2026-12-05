#!/usr/bin/env python3
"""Ghost-Lattice x Numerai telemetry service.

One small FastAPI app that puts the model's evidence next to the live
tournament, so the only question a human has to answer is "is this working?".

    GET /api/health          liveness + uptime
    GET /api/model           retrain metrics: scores, blocks, per-era curve
    GET /api/round           current round, times, seconds to close
    GET /api/leaderboard     public leaderboard around the top of the field
    GET /api/submissions     exported CSVs on disk, with signal statistics
    GET /api/signal          signal distribution + strongest names in a file
    GET /                     the dashboard

Numbers come from real artifacts only:

  * `code/numerai_retrain_results.json` (preferred) or
    `code/numerai_v6_eval_results.json` for model performance
  * `numerapi`'s public endpoints for round + leaderboard (no keys needed)
  * `code/submissions/*.csv` for what was actually exported

Set NUMERAI_USERNAME to highlight our own row on the leaderboard.
"""

from __future__ import annotations

import csv
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

APP_DIR = Path(__file__).resolve().parent
CODE_DIR = Path(os.environ.get("GL_CODE_DIR", APP_DIR.parent / "code"))
STATIC_DIR = APP_DIR / "static"
# Phantom/ is the home of every live submission we actually send.
SUBMISSIONS = Path(os.environ.get(
    "GL_SUBMISSIONS_DIR", APP_DIR.parent / "Phantom" / "submissions"))
STARTED = time.time()

# The model slot the dashboard scores against (override with NUMERAI_MODEL_ID).
os.environ.setdefault("NUMERAI_MODEL_ID", "cfcff807-6e50-440e-be50-74b52758054c")

app = FastAPI(title="Ghost-Lattice Numerai Telemetry", version="1.0.0")

# ---------------------------------------------------------------------------
# Tiny TTL cache for the public Numerai endpoints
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


def _api():
    import numerapi

    kwargs = {"verbosity": "error"}
    pub = os.environ.get("NUMERAI_PUBLIC_ID", "")
    sec = os.environ.get("NUMERAI_SECRET_KEY", "")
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
    close = datetime.fromisoformat(info["closeTime"].replace("Z", "+00:00"))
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


def _leaderboard(limit: int):
    api = _api()
    rows = api.get_leaderboard(limit=limit)
    return _jsonable(rows)


@app.get("/api/leaderboard")
def leaderboard(limit: int = Query(50, ge=1, le=500)) -> JSONResponse:
    username = os.environ.get("NUMERAI_USERNAME", "").strip()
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
    if not signals:
        return {"file": path.name, "rows": 0}
    values = [v for _, v in signals]
    top = sorted(signals, key=lambda t: t[1], reverse=True)[:12]
    bottom = sorted(signals, key=lambda t: t[1])[:12]
    return {
        "file": path.name,
        "round": path.stem.rsplit("_", 1)[-1],
        "rows": len(values),
        "signal_min": min(values),
        "signal_max": max(values),
        "signal_mean": sum(values) / len(values),
        "top": [{"ticker": t, "signal": round(v, 6)} for t, v in top],
        "bottom": [{"ticker": t, "signal": round(v, 6)} for t, v in bottom],
        "modified_at": datetime.fromtimestamp(
            path.stat().st_mtime, timezone.utc).isoformat(),
    }


@app.get("/api/submissions")
def submissions() -> JSONResponse:
    return JSONResponse({"files": [_scan_csv(p) for p in _submission_files()]})


@app.get("/api/signal")
def signal(file: Optional[str] = None) -> JSONResponse:
    files = _submission_files()
    if not files:
        raise HTTPException(404, "no submission CSVs exported yet")
    target = next((p for p in files if p.name == file), files[0]) if file \
        else files[0]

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


@app.get("/api/health")
def health() -> JSONResponse:
    return JSONResponse({
        "status": "ok",
        "uptime_s": round(time.time() - STARTED, 1),
        "code_dir": str(CODE_DIR),
        "results": (_results_path() or Path("none")).name,
        "submissions": len(_submission_files()),
    })


# ---------------------------------------------------------------------------
# Per-round scores (Numerai)
# ---------------------------------------------------------------------------

def _scores_payload(number: Optional[int] = None) -> Dict[str, Any]:
    import warnings

    import sys as _sys
    _sys.path.insert(0, str(APP_DIR.parent / "Phantom"))
    from check_round_result import (
        find_newest_round, resolve_model, round_info, round_slot, score_rows,
    )

    api = _api()
    model = resolve_model(api, None)
    number = number if number is not None else find_newest_round(api, model)

    info = round_info(api, number)
    slot = round_slot(api, model, number)
    daily = [r for r in score_rows(api, model)
             if str(r.get("roundNumber", r.get("round_number", number))) == str(number)]

    rows: List[Dict[str, Any]] = []
    round_resolved = None
    if slot is not None:
        round_resolved = bool(slot.get("roundResolved"))
        for s in (slot.get("submissionScores") or []):
            rows.append({
                "field": str(s.get("displayName")),
                "value": _jsonable(s.get("value")),
                "percentile": _jsonable(s.get("percentile")),
                "date": _jsonable(s.get("date")),
            })

    now = datetime.now(timezone.utc)
    close = None
    if info.get("closeTime"):
        try:
            close = datetime.fromisoformat(
                str(info["closeTime"]).replace("Z", "+00:00"))
        except (TypeError, ValueError):
            close = None
    closed = bool(close and now >= close)

    return {
        "model": model,
        "round": number,
        "closed": closed,
        "round_resolved": round_resolved,
        "close_time": _jsonable(info.get("closeTime")),
        "score_time": _jsonable(info.get("scoreTime")),
        "resolve_time": _jsonable(info.get("resolveTime")),
        "checked_utc": now.isoformat(),
        "scores": rows,
        "daily_scores": _jsonable(daily[:20]),
    }


@app.get("/api/scores")
def scores(round: Optional[int] = Query(None)) -> JSONResponse:
    try:
        number = round
        data = cached(
            f"scores:{os.environ.get('NUMERAI_MODEL_ID', '')}:{number}",
            300, lambda: _scores_payload(number))
    except Exception as exc:  # network / auth / schema drift
        return JSONResponse({"error": str(exc)[:400]}, status_code=502)
    return JSONResponse(data)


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
