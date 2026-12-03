#!/usr/bin/env python3
"""Report how a submitted round scored, once Numerai has scored it.

A round is not scored at the moment it closes.  For round 1412 the timeline is:

    closeTime     2026-12-04 12:00 UTC   submissions stop counting
    scoringStart  2026-12-09             the canonical window opens
    scoringEnd    2027-03-02             the canonical window closes
    resolveTime   2027-03-02 16:00 UTC

The canonical scores (``canon_neutral_corr``, ``canon_neutral_bmc``) are
averaged over that 60-day window, so the *final* number for a round lands
months later.  Interim per-day CORR appears sooner.  This script therefore
reports whatever exists now and says plainly what is still pending, instead of
printing zeros that could be mistaken for a bad score.

Endpoints, both verified against numerapi 3.1.1:

  * ``submission_scores(model_id)`` -- resolved per-day scores; empty until the
    first scoring day completes.  This is the non-deprecated source.
  * ``round_model_performances_v2(model_id)`` -- one entry per round, with
    ``roundResolved`` and a ``submissionScores`` list whose ``value`` and
    ``percentile`` stay null until scored.  Deprecated but the only way to see
    an unresolved round's slot.

Exit status:
    0  scores were found and printed
    2  the round exists but is not scored yet (safe for a cron to retry)
    1  something went wrong (auth, unknown round, no submission)

Usage:
    python check_round_result.py                 # newest round with a submission
    python check_round_result.py --round 1412
    python check_round_result.py --round 1412 --json
    python check_round_result.py --round 1412 --wait --interval 3600 --timeout 86400
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def resolve_model(api, model_id: str | None) -> str:
    import os

    model = model_id or os.environ.get("NUMERAI_MODEL_ID")
    if model:
        return model
    models = api.get_models() or {}
    if len(models) == 1:
        name, model = next(iter(models.items()))
        print(f"  model inferred from the single slot: {name} ({model})", flush=True)
        return model
    if not models:
        raise SystemExit("no model slot on this account")
    raise SystemExit("multiple models; pass --model-id. Options: "
                     + ", ".join(f"{n}={i}" for n, i in models.items()))


def minutes_left(when) -> float | None:
    if when is None:
        return None
    try:
        ts = when if isinstance(when, datetime) else datetime.fromisoformat(
            str(when).replace("Z", "+00:00"))
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        return (ts - datetime.now(timezone.utc)).total_seconds() / 60.0
    except (TypeError, ValueError):
        return None


def human_minutes(mins: float | None) -> str:
    if mins is None:
        return "unknown"
    if mins < 0:
        return f"{abs(mins) / 60.0:.1f}h ago"
    if mins < 120:
        return f"{mins:.0f} min"
    return f"{mins / 60.0:.1f}h"


def find_newest_round(api, model: str) -> int:
    subs = api.get_submission_filenames(model_id=model)
    rounds = sorted({int(s["round_num"]) for s in subs if s.get("round_num")})
    if not rounds:
        raise SystemExit("this model has no submissions yet")
    return rounds[-1]


def round_info(api, number: int) -> dict:
    for r in api.list_rounds():
        if r.get("number") == number:
            return r
    return {}


def score_rows(api, model: str) -> list[dict]:
    """Resolved per-day scores, newest first.  Empty before the first day."""
    try:
        return api.submission_scores(model) or []
    except Exception as exc:
        print(f"  note: submission_scores unavailable ({type(exc).__name__}: "
              f"{str(exc)[:120]})", flush=True)
        return []


def round_slot(api, model: str, number: int) -> dict | None:
    """This round's entry from the deprecated-but-useful performances endpoint."""
    try:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            perf = api.round_model_performances_v2(model) or []
    except Exception as exc:
        print(f"  note: round_model_performances_v2 unavailable "
              f"({type(exc).__name__}: {str(exc)[:120]})", flush=True)
        return None
    for entry in perf:
        if int(entry.get("roundNumber", -1)) == number:
            return entry
    return None


def print_slot_table(slot: dict) -> tuple[int, list[dict]]:
    """Print displayName/value/percentile, return (n values, collected rows)."""
    scores = slot.get("submissionScores") or []
    rows, scored = [], 0
    print(f"\n  round scores ({len(scores)} field(s) reported):")
    print(f"    {'field':<26} {'value':>12} {'percentile':>11}")
    print(f"    {'-' * 26} {'-' * 12} {'-' * 11}")
    for s in scores:
        name = str(s.get("displayName"))
        val = s.get("value")
        pct = s.get("percentile")
        scored += 1 if val is not None else 0
        rows.append({"field": name, "value": val, "percentile": pct,
                     "date": s.get("date"), "day": s.get("day")})
        shown = "-" if val is None else f"{val:+.6f}"
        shown_pct = "-" if pct is None else f"{pct:.4f}"
        print(f"    {name:<26} {shown:>12} {shown_pct:>11}")
    return scored, rows


def fetch_once(api, model: str, number: int) -> tuple[int, dict]:
    """One attempt.  Returns (exit_code, payload)."""
    info = round_info(api, number)
    slot = round_slot(api, model, number)
    daily = [r for r in score_rows(api, model)
             if str(r.get("roundNumber", r.get("round_number", number))) == str(number)]

    payload: dict = {
        "round": number,
        "closed": False,
        "round_resolved": bool(slot.get("roundResolved")) if slot else None,
        "checked_utc": datetime.now(timezone.utc).isoformat(),
        "scores": [],
        "daily_scores": daily,
    }

    print(f"\nround {number}")
    if info:
        close_left = minutes_left(info.get("closeTime"))
        payload["closeTime"] = str(info.get("closeTime"))
        payload["scoringEnd"] = str(info.get("resolveTime"))
        payload["closed"] = close_left is not None and close_left <= 0
        print(f"  close time      : {info.get('closeTime')} "
              f"({'closed ' + human_minutes(close_left) if payload['closed'] else 'in ' + human_minutes(close_left)})")
        print(f"  round resolved  : {info.get('resolvedGeneral')}")
        print(f"  final score after: {info.get('resolveTime')}")

    if not payload["closed"]:
        print("\n  PENDING: this round is still open, so nothing can be scored.")
        return 2, payload

    if slot is not None:
        print(f"  roundResolved   : {slot.get('roundResolved')}")
        scored, rows = print_slot_table(slot)
        payload["scores"] = rows
        payload["scored_fields"] = scored
        if scored == 0:
            print("\n  PENDING: scores exist as fields but all values are still null.")
            print("  Numerai applies a data delay before the first scoring day, so")
            print("  the first CORR usually appears a few days after close.")
            return 2, payload
        return 0, payload

    if daily:
        print(f"\n  resolved daily scores: {len(daily)}")
        for row in daily[:20]:
            print("   ", json.dumps(row, default=str)[:200])
        return 0, payload

    print("\n  PENDING: no score rows for this round yet.")
    return 2, payload


def main() -> int:
    ap = argparse.ArgumentParser(description="Report a Numerai round's score")
    ap.add_argument("--round", type=int, default=None,
                    help="round number (default: newest round with a submission)")
    ap.add_argument("--model-id", default=None)
    ap.add_argument("--env-file", type=Path, default=HERE / "NMR-API-KEY.env")
    ap.add_argument("--json", action="store_true", help="print JSON at the end")
    ap.add_argument("--wait", action="store_true",
                    help="re-check until scored, the round closes, or --timeout")
    ap.add_argument("--interval", type=int, default=3600,
                    help="seconds between checks with --wait (default: 3600)")
    ap.add_argument("--timeout", type=int, default=6 * 3600,
                    help="give up after this many seconds with --wait (default: 6h)")
    args = ap.parse_args()

    from numerapi import NumerAPI

    from fetch_numerai_data import load_credentials

    pub, sec = load_credentials(args.env_file)
    if not (pub and sec):
        raise SystemExit(f"no credentials in {args.env_file} or the environment")
    api = NumerAPI(public_id=pub, secret_key=sec)

    model = resolve_model(api, args.model_id)
    number = args.round if args.round is not None else find_newest_round(api, model)

    deadline = time.time() + args.timeout
    while True:
        code, payload = fetch_once(api, model, number)
        if code == 0 or not args.wait:
            break
        wait_for = args.interval
        # No point sleeping past the close time: nothing can be scored until then.
        info = round_info(api, number)
        left = minutes_left(info.get("closeTime")) if info else None
        if left is not None and left > 0:
            wait_for = max(60, min(wait_for, int(left * 60) + 30))
        if time.time() + wait_for > deadline:
            print(f"\n  stopping: another check would pass the {args.timeout}s timeout")
            break
        print(f"\n  re-checking in {wait_for}s (Ctrl-C to stop) ...", flush=True)
        time.sleep(wait_for)

    if args.json:
        print("\n" + json.dumps(payload, indent=2, default=str))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
