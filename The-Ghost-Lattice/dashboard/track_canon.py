#!/usr/bin/env python3
"""Archive the first canon print of every round, so the deck can show it later.

The Scores panel can poll Numerai while it is open, but nobody has the tab open
at the moment a canon value first appears. This script records that moment in a
small committed artifact, so the print survives the tab being closed (and the
free instance being asleep).

It is idempotent and append-only in spirit: an earlier ``first_print_at`` for a
round is never replaced by a later one, only metrics that were missing get
added.

Usage:
    python track_canon.py                 # every round Numerai still serves
    python track_canon.py --round 1418    # one round only
    python track_canon.py --dry-run       # report, write nothing

Exit status: 0 when the artifact is already current, 10 when it was rewritten
(so a scheduler can decide whether to commit).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "data" / "canon_prints.json"
MODEL_ID = os.environ.get(
    "NUMERAI_MODEL_ID", "cfcff807-6e50-440e-be50-74b52758054c")


def _api():
    from numerapi import NumerAPI

    pub = os.environ.get("NUMERAI_PUBLIC_ID", "").strip()
    sec = os.environ.get("NUMERAI_SECRET_KEY", "").strip()
    if pub and sec:
        return NumerAPI(public_id=pub, secret_key=sec, verbosity="error")
    return NumerAPI(verbosity="error")


def _iso(value) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc).isoformat()
    text = str(value).strip()
    if not text:
        return None
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).astimezone(
            timezone.utc).isoformat()
    except ValueError:
        return text


def collect(rows: list[dict], only_round: int | None) -> dict[str, dict]:
    """Group canon rows by round, keeping the earliest print per metric."""
    rounds: dict[str, dict] = {}
    for row in rows:
        name = str(row.get("displayName") or "")
        if not name.startswith("canon_"):
            continue
        try:
            number = int(row.get("roundNumber") or 0)
        except (TypeError, ValueError):
            continue
        if not number or (only_round and number != only_round):
            continue
        value = row.get("value")
        if value is None:
            continue
        entry = rounds.setdefault(str(number), {"metrics": {}})
        stamped = _iso(row.get("date")) or _iso(row.get("roundScoreTime"))
        print_at = stamped
        current = entry["metrics"].get(name)
        if current is None or (print_at and print_at < current["first_print_at"]):
            entry["metrics"][name] = {
                "value": float(value),
                "percentile": (float(row["percentile"])
                               if row.get("percentile") is not None else None),
                "day": row.get("day"),
                "first_print_at": print_at,
            }
        if print_at:
            firsts = [m["first_print_at"] for m in entry["metrics"].values()
                      if m.get("first_print_at")]
            if firsts:
                entry["first_print_at"] = min(firsts)
    return rounds


def main() -> int:
    ap = argparse.ArgumentParser(description="archive first canon prints")
    ap.add_argument("--round", type=int, default=None)
    ap.add_argument("--model-id", default=MODEL_ID)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    try:
        rows = _api().submission_scores(args.model_id) or []
    except Exception as exc:  # network or schema drift
        print(f"could not read submission scores: {exc}", file=sys.stderr)
        return 1

    fresh = collect(rows, args.round)
    if not fresh:
        print("no canon values published yet; nothing to archive")
        return 0

    try:
        existing = json.loads(args.out.read_text(encoding="utf-8"))
    except Exception:
        existing = {"model": args.model_id, "rounds": {}}
    merged = existing.setdefault("rounds", {})
    changed = False

    for number, entry in fresh.items():
        old = merged.get(number)
        if old is None:
            merged[number] = entry
            changed = True
            continue
        for name, metric in entry["metrics"].items():
            if name not in old["metrics"]:
                old["metrics"][name] = metric
                changed = True
        firsts = [m["first_print_at"] for m in old["metrics"].values()
                  if m.get("first_print_at")]
        earliest = min(firsts) if firsts else old.get("first_print_at")
        if earliest and earliest != old.get("first_print_at"):
            old["first_print_at"] = earliest
            changed = True

    if not changed:
        print(f"artifact already current for {len(fresh)} round(s)")
        return 0

    payload = {
        "model": args.model_id,
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "source": "api-tournament.numer.ai/submission_scores",
        "note": "First canon print per round, archived by track_canon.py.",
        "rounds": merged,
    }
    if args.dry_run:
        print(json.dumps(payload, indent=2)[:1200])
        return 10
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {args.out} · rounds {', '.join(sorted(merged))}")
    return 10


if __name__ == "__main__":
    raise SystemExit(main())
