#!/usr/bin/env python3
"""Refresh the Numerai v6.0 snapshots used by this project.

The eval and submission scripts read fixed filenames out of
``Edge-Of-Chaos/data/Numerai/v6.0``:

    live.parquet                     current live universe (~7k rows, small)
    live_example_preds.csv           the round's example predictions
    features.json                    declared feature sets and targets
    validation_current_small.parquet validation history, small feature set

This script fills those in.  It exists because the snapshots on disk were
vintage 2026-11-25 while the open round is 1412 with datestamp 2026-12-02, and
nothing in the repo could fetch a newer one.

Notes that shaped the design:

  * Dataset downloads do not need credentials.  ``dataset(filename:)`` is an
    unauthenticated GraphQL query returning a signed S3 URL, so ``--check`` and
    ``--live`` work with no keys.  Credentials are only needed to *submit*.
  * A full ``validation.parquet`` is ~2.8M rows x 1068 columns (roughly 11 GB),
    and the data directory had 11 GB free.  ``--validation`` therefore defaults
    to ``remote``: read only the small feature set straight out of the parquet
    over HTTP range requests, never materialising the full file.  ``full``
    downloads it first and needs the disk; it refuses unless ``--allow-full``.
  * The old live snapshot is archived rather than overwritten in place, so a
    submission written for a past round can still be reproduced.

Usage:
    python fetch_numerai_data.py --check
    python fetch_numerai_data.py --live
    python fetch_numerai_data.py --live --validation
    python fetch_numerai_data.py --validation --row-group-limit 1 --out-dir /tmp/x

``--check`` only talks to the API and prints round state, so it is the safe
first thing to run: it also tells you how long is left before the round closes.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA_ROOT = HERE.parents[1] / "data" / "Numerai" / "v6.0"
DEFAULT_VERSION = "v6.0"
TOURNAMENT_ID = 8                     # Numerai "main" tournament
ID_COLS = ("numerai_ticker", "date", "data_type")
SCORE_TARGET = "target_jupiter_60"

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def log(msg: str = "") -> None:
    print(msg, flush=True)


# ---------------------------------------------------------------------------
# Credentials (optional)
# ---------------------------------------------------------------------------

def load_credentials(env_file: Path | None) -> tuple[str | None, str | None]:
    """Public id / secret key from the environment, or from an env file.

    Numerai's own variable names are read first, then this project's older
    ``NUMERAI_ID`` style, so an existing file keeps working.  Anything missing
    is fine: downloading does not require auth.
    """
    pub = os.environ.get("NUMERAI_PUBLIC_ID") or os.environ.get("NUMERAI_ID")
    sec = os.environ.get("NUMERAI_SECRET_KEY") or os.environ.get("NUMERAI_SECRET")

    if env_file is not None:
        if not env_file.exists():
            log(f"  env file not found, ignoring: {env_file}")
        else:
            for line in env_file.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k, v = k.strip(), v.strip().strip('"').strip("'")
                if k in ("NUMERAI_PUBLIC_ID", "NUMERAI_ID") and not pub:
                    pub = v
                elif k in ("NUMERAI_SECRET_KEY", "NUMERAI_SECRET") and not sec:
                    sec = v
    return pub or None, sec or None


# ---------------------------------------------------------------------------
# Round state
# ---------------------------------------------------------------------------

def round_state(api) -> dict:
    """Current round, its close time and dataset datestamp."""
    number = api.get_current_round()
    rounds = api.list_rounds()
    info = next((r for r in rounds if r.get("number") == number), None)
    if info is None:
        return {"number": number, "error": "round not found in list_rounds()"}

    out = {
        "number": number,
        "openTime": info.get("openTime"),
        "closeTime": info.get("closeTime"),
        "closeStakingTime": info.get("closeStakingTime"),
        "dataDatestamp": info.get("dataDatestamp"),
        "resolvedGeneral": info.get("resolvedGeneral"),
    }
    for key in ("closeTime", "closeStakingTime"):
        raw = out.get(key)
        if not raw:
            continue
        try:
            when = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
            left = (when - datetime.now(timezone.utc)).total_seconds() / 60.0
            out[key + "_minutes_left"] = round(left, 1)
        except ValueError:
            pass
    return out


# ---------------------------------------------------------------------------
# Dataset helpers
# ---------------------------------------------------------------------------

def dataset_url(api, filename: str, round_num: int | None = None) -> str:
    query = """
    query ($filename: String!, $round: Int, $tournament: Int) {
        dataset(filename: $filename, round: $round, tournament: $tournament)
    }
    """
    res = api.raw_query(query, {"filename": filename, "round": round_num,
                                "tournament": TOURNAMENT_ID})
    return res["data"]["dataset"]


def read_features(root: Path, version: str) -> dict:
    path = root / "features.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def small_feature_set(meta: dict) -> list[str]:
    return list(meta.get("feature_sets", {}).get("small", []))


def target_list(meta: dict) -> list[str]:
    targets = meta.get("targets", [])
    if isinstance(targets, dict):
        targets = list(targets.keys())
    targets = [str(t) for t in targets]
    if SCORE_TARGET not in targets:
        targets.append(SCORE_TARGET)
    return targets


def archive_existing(path: Path) -> Path | None:
    """Move an existing live snapshot aside, tagged with the era it holds."""
    if not path.exists():
        return None
    try:
        import pyarrow.parquet as pq
        import pandas as pd
        dates = pq.ParquetFile(path).read(columns=["date"]).column("date").to_pandas()
        era = str(pd.to_datetime(dates).dt.date.max())
    except Exception:
        era = datetime.now(timezone.utc).strftime("%Y%m%d")
    dest = path.with_name(f"{path.stem}_{era.replace('-', '')}{path.suffix}")
    if dest.exists():
        return dest
    shutil.move(str(path), str(dest))
    return dest


# ---------------------------------------------------------------------------
# Live snapshot
# ---------------------------------------------------------------------------

def datestamp_to_date(datestamp) -> "object | None":
    """Round `dataDatestamp` (20261202) as a date, or None if unusable."""
    if datestamp is None:
        return None
    try:
        return datetime.strptime(str(int(datestamp)), "%Y%m%d").date()
    except (TypeError, ValueError):
        return None


def live_era(path: Path):
    import pyarrow.parquet as pq
    import pandas as pd
    dates = pq.ParquetFile(path).read(columns=["date"]).column("date").to_pandas()
    return pd.to_datetime(dates).dt.date.max()


def fetch_live(api, root: Path, version: str, force: bool,
               expected_era=None, tolerance_days: int = 2) -> Path:
    """Download live.parquet, archive the previous one, verify the new one.

    An existing file is kept only when its era matches the round's datestamp;
    "the file exists" is not the same as "the file is current", which is the
    mistake that left this project submitting against a week-old universe.
    """
    import pyarrow.parquet as pq
    import pandas as pd

    dest = root / "live.parquet"
    remote = f"{version}/live.parquet"

    if dest.exists() and not force:
        era = live_era(dest)
        if expected_era is None or (expected_era - era).days <= tolerance_days:
            log(f"  existing live.parquet era {era} is current; keeping it")
            return dest
        log(f"  existing live.parquet era {era} is stale vs round era "
            f"{expected_era}; refreshing")

    archived = archive_existing(dest)
    if archived:
        log(f"  archived previous snapshot -> {archived.name}")

    log(f"  downloading {remote} ...")
    t0 = time.time()
    api.download_dataset(remote, str(dest))
    log(f"  done in {time.time() - t0:.1f}s ({dest.stat().st_size / 1e6:.1f} MB)")

    pf = pq.ParquetFile(dest)
    dates = pd.to_datetime(pf.read(columns=["date"]).column("date").to_pandas())
    era = dates.dt.date.max()
    log(f"  live era: {era} | rows: {pf.metadata.num_rows} | "
        f"eras: {dates.dt.date.nunique()}")
    if expected_era is not None and abs((expected_era - era).days) > tolerance_days:
        log(f"  WARNING: live era {era} does not match the round datestamp "
            f"{expected_era}; verify before submitting.")
    return dest


def fetch_live_example(api, root: Path, version: str, force: bool) -> Path | None:
    """The round's example predictions -- used to check the live universe.

    Always refreshed: the file is round-scoped and tiny (~130 KB), so reusing a
    previous round's copy would silently validate the wrong universe.
    """
    dest = root / "live_example_preds.csv"
    try:
        log(f"  downloading {version}/live_example_preds.csv ...")
        api.download_dataset(f"{version}/live_example_preds.csv", str(dest))
        return dest
    except Exception as exc:                     # non-fatal: only a sanity check
        log(f"  WARNING: example predictions unavailable ({type(exc).__name__}: "
            f"{str(exc)[:120]})")
        return dest if dest.exists() else None


def fetch_features(api, root: Path, version: str, force: bool) -> Path:
    dest = root / "features.json"
    if dest.exists() and not force:
        log(f"  existing features.json kept (use --force to replace)")
        return dest
    log(f"  downloading {version}/features.json ...")
    api.download_dataset(f"{version}/features.json", str(dest))
    return dest


# ---------------------------------------------------------------------------
# Validation snapshot
# ---------------------------------------------------------------------------

def fetch_validation_remote(api, root: Path, version: str,
                            meta: dict, row_group_limit: int | None) -> Path:
    """Read only the needed columns of validation.parquet over HTTP.

    Full-file download is ~11 GB; the small feature set plus identifiers and
    targets is well under 2 GB, so the columns are fetched with range requests
    and streamed to disk one row group at a time.
    """
    import fsspec
    import pyarrow as pa
    import pyarrow.parquet as pq

    dest = root / "validation_current_small.parquet"
    url = dataset_url(api, f"{version}/validation.parquet")
    log(f"  remote source: .../{url.split('?')[0].split('/')[-3]}/validation.parquet")

    wanted = list(ID_COLS) + small_feature_set(meta) + target_list(meta)
    fs_file = fsspec.open(url, "rb")
    writer = None
    total = 0
    t0 = time.time()

    with fs_file as fh:
        pf = pq.ParquetFile(fh)
        names = set(pf.schema_arrow.names)
        cols = [c for c in wanted if c in names]
        absent = [c for c in wanted if c not in names]
        if absent:
            log(f"  note: {len(absent)} requested column(s) absent, e.g. {absent[:4]}")
        if "date" not in cols:
            raise SystemExit("validation.parquet has no `date` column")

        n_groups = pf.metadata.num_row_groups
        if row_group_limit is not None:
            n_groups = min(n_groups, row_group_limit)
        log(f"  {pf.metadata.num_rows:,} rows in {pf.metadata.num_row_groups} "
            f"row group(s); reading {len(cols)} columns from {n_groups}")

        for i in range(n_groups):
            tbl = pf.read_row_group(i, columns=cols)
            if writer is None:
                writer = pq.ParquetWriter(dest, tbl.schema)
            writer.write_table(tbl)
            total += tbl.num_rows
            done = time.time() - t0
            log(f"    row group {i + 1}/{n_groups}: {total:,} rows "
                f"({done:.0f}s elapsed)")
            del tbl

    if writer is None:
        raise SystemExit("nothing read from validation.parquet")
    writer.close()

    tbl = pq.ParquetFile(dest).read(columns=["date"])
    dates = tbl.column("date").to_pandas()
    log(f"  wrote {dest.name}: {total:,} rows | eras: {dates.nunique()} | "
        f"{dates.min()} -> {dates.max()}")
    return dest


def fetch_validation_full(api, root: Path, version: str, allow_full: bool) -> Path:
    """Download the whole validation.parquet, then slice it to the small set."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    if not allow_full:
        raise SystemExit(
            "refusing --validation-mode full: validation.parquet is ~11 GB and the "
            "data volume has little headroom.\nUse --validation-mode remote "
            "(default), or pass --allow-full if you have the space.")

    full = root / f"validation_{version.replace('.', '')}_full.parquet"
    log(f"  downloading {version}/validation.parquet (large) ...")
    api.download_dataset(f"{version}/validation.parquet", str(full))

    meta = read_features(root, version)
    keep = [c for c in list(ID_COLS) + small_feature_set(meta) + target_list(meta)
            if c in set(pq.ParquetFile(full).schema_arrow.names)]
    dest = root / "validation_current_small.parquet"
    pf = pq.ParquetFile(full)
    writer = None
    total = 0
    for i in range(pf.num_row_groups):
        tbl = pf.read_row_group(i, columns=keep)
        if writer is None:
            writer = pq.ParquetWriter(dest, tbl.schema)
        writer.write_table(tbl)
        total += tbl.num_rows
        log(f"    sliced row group {i + 1}/{pf.num_row_groups}: {total:,} rows")
    writer.close()
    full.unlink()
    log(f"  wrote {dest.name}: {total:,} rows; removed the full download")
    return dest


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(
        description="Refresh Numerai v6.0 snapshots (live + validation vintages)")
    ap.add_argument("--version", default=DEFAULT_VERSION,
                    help=f"dataset version (default: {DEFAULT_VERSION})")
    ap.add_argument("--out-dir", type=Path, default=DATA_ROOT,
                    help=f"destination directory (default: {DATA_ROOT})")
    ap.add_argument("--env-file", type=Path, default=None,
                    help="optional file holding NUMERAI_PUBLIC_ID / NUMERAI_SECRET_KEY")
    ap.add_argument("--check", action="store_true",
                    help="print round state and available files, download nothing")
    ap.add_argument("--live", action="store_true",
                    help="refresh live.parquet and the example predictions")
    ap.add_argument("--validation", action="store_true",
                    help="refresh validation_current_small.parquet")
    ap.add_argument("--validation-mode", choices=("remote", "full"), default="remote",
                    help="remote = read only needed columns over HTTP (default)")
    ap.add_argument("--allow-full", action="store_true",
                    help="permit --validation-mode full (~11 GB download)")
    ap.add_argument("--row-group-limit", type=int, default=None,
                    help="read only the first N validation row groups (testing)")
    ap.add_argument("--force", action="store_true",
                    help="replace existing files instead of keeping them")
    args = ap.parse_args()

    from numerapi import NumerAPI

    pub, sec = load_credentials(args.env_file)
    if pub and sec:
        api = NumerAPI(public_id=pub, secret_key=sec)
        log("auth: credentials found (public id + secret key)")
    else:
        api = NumerAPI()
        log("auth: none -- fine for downloading, required for submitting")

    log(f"version: {args.version}")
    log(f"out dir: {args.out_dir}")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    try:
        state = round_state(api)
    except Exception as exc:
        log(f"FATAL: cannot read round state ({type(exc).__name__}: {exc})")
        return 1

    log("\nround state:")
    for k in ("number", "dataDatestamp", "openTime", "closeTime",
              "closeStakingTime", "closeTime_minutes_left",
              "closeStakingTime_minutes_left"):
        if k in state:
            log(f"  {k}: {state[k]}")
    left = state.get("closeTime_minutes_left")
    if isinstance(left, (int, float)) and left < 0:
        log("  WARNING: this round has already closed.")

    if args.check:
        log("\navailable datasets:")
        try:
            for name in api.list_datasets():
                log(f"  {name}")
        except Exception as exc:
            log(f"  (list_datasets failed: {type(exc).__name__}: {exc})")
        log("\n--check only: nothing downloaded.")
        return 0

    if not (args.live or args.validation):
        log("\nnothing selected: pass --live and/or --validation "
            "(or --check to inspect state only).")
        return 0

    log("")
    features_path = fetch_features(api, args.out_dir, args.version, args.force)
    meta = json.loads(features_path.read_text(encoding="utf-8"))
    log(f"  small feature set: {len(small_feature_set(meta))} | "
        f"targets: {len(target_list(meta))}")

    live_path = None
    example_path = None
    if args.live:
        log("")
        expected_era = datestamp_to_date(state.get("dataDatestamp"))
        live_path = fetch_live(api, args.out_dir, args.version, args.force,
                               expected_era=expected_era)
        example_path = fetch_live_example(api, args.out_dir, args.version, args.force)

        # Universe agreement is the strongest cheap proof the snapshot matches
        # the round: identical row counts and identical ticker sets.
        if example_path is not None:
            import pandas as pd
            import pyarrow.parquet as pq
            live_tk = pq.ParquetFile(live_path).read(
                columns=["numerai_ticker"]).column("numerai_ticker").to_pandas()
            ex = pd.read_csv(example_path)
            agree = set(live_tk) == set(ex["numerai_ticker"])
            log(f"  universe matches example predictions: {agree} "
                f"({len(live_tk)} vs {len(ex)} tickers)")
            if not agree:
                log("  WARNING: universes differ; do not submit against this snapshot.")

    validation_path = None
    if args.validation:
        log("")
        if args.validation_mode == "remote":
            validation_path = fetch_validation_remote(
                api, args.out_dir, args.version, meta, args.row_group_limit)
        else:
            validation_path = fetch_validation_full(
                api, args.out_dir, args.version, args.allow_full)

    # ── Snapshot record ───────────────────────────────────────────────
    import pyarrow.parquet as pq
    import pandas as pd

    snapshot = {
        "dataset": args.version,
        "source": "api-tournament.numer.ai",
        "round": state.get("number"),
        "dataDatestamp": state.get("dataDatestamp"),
        "closeTime": state.get("closeTime"),
        "features": len(small_feature_set(meta)),
        "score_target": SCORE_TARGET,
        "fetched_utc": datetime.now(timezone.utc).isoformat(),
    }
    if live_path is not None:
        dates = pd.to_datetime(pq.ParquetFile(live_path).read(
            columns=["date"]).column("date").to_pandas())
        snapshot.update({
            "file": "live.parquet",
            "rows": int(pq.ParquetFile(live_path).metadata.num_rows),
            "eras": [str(dates.min().date()), str(dates.max().date())],
            "n_eras": int(dates.dt.date.nunique()),
        })
        snapshot["live_era"] = str(dates.dt.date.max())
    if validation_path is not None:
        dates = pq.ParquetFile(validation_path).read(
            columns=["date"]).column("date").to_pandas()
        snapshot["validation"] = {
            "file": validation_path.name,
            "rows": int(pq.ParquetFile(validation_path).metadata.num_rows),
            "eras": [str(pd.to_datetime(dates).min().date()),
                     str(pd.to_datetime(dates).max().date())],
            "n_eras": int(pd.to_datetime(dates).dt.date.nunique()),
            "mode": args.validation_mode,
            "complete": args.row_group_limit is None,
        }

    snap_file = args.out_dir / "snapshot.json"
    # default=str: numerapi hands back datetime objects for round timestamps.
    snap_file.write_text(json.dumps(snapshot, indent=2, default=str),
                         encoding="utf-8")
    log(f"\nwrote {snap_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
