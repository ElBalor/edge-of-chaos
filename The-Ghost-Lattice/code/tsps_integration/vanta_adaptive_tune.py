"""Tune the anchored online readout without ever looking at the holdout.

The adaptive path ships with defaults (``window=128, refit_every=8,
anchor_weight=1.0, alpha=10``) that were never fitted to this task, while the
static readout was trained with a tuned ``alpha``. Comparing those two directly
is not a comparison, it is a handicap.

This script gives the adaptive path the same courtesy:

1. Split the calibration half into an inner anchor block and an inner tuning
   block (first half / second half of the calibration episodes).
2. Sweep the readout's knobs, streaming the tuning block with post-forecast
   feedback only, and score each configuration on that block.
3. Refit the winning configuration on the **full** calibration half and stream
   the untouched holdout.

The holdout never informs the sweep, so the final number is still out of sample.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(Path(__file__).resolve().parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

from tsps_integration.ghost_lattice_tsps import (  # noqa: E402
    OnlineAdaptiveTSPSReadout, TSPSGhostLatticeModel)
from tsps_integration.vanta_stress_v3 import (  # noqa: E402
    block_bootstrap, episode_ledger, episode_stats, size_position, sn8_score)

THRESHOLD = 0.02   # the value v3 selected on the calibration half
LEVERAGE = 0.5


def stream(base, windows, scaled_targets, last_prices, target_paths, lo, hi,
           threshold, leverage, **knobs) -> list[dict]:
    """Stream [lo, hi) with the online readout; observe only after forecasting."""
    readout = OnlineAdaptiveTSPSReadout(base, **knobs).fit_calibration(
        windows[:lo] if lo else windows[:0], scaled_targets[:lo] if lo else scaled_targets[:0])
    episodes = []
    for i in range(lo, hi):
        move = float(readout.predict_sparse(windows[i])[-1]) - float(windows[i][-1, 0])
        episodes.append(episode_ledger(size_position(move, threshold, leverage),
                                       float(last_prices[i]), target_paths[i]))
        readout.observe(windows[i], scaled_targets[i])
    return episodes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--stride-bars", type=int, default=600)
    args = ap.parse_args()

    z = np.load(args.data)
    windows, scaled_targets = z["windows"], z["targets"]
    last_prices, target_paths = z["raw_last"], z["raw_targets"]
    base = TSPSGhostLatticeModel.load(args.artifact)
    n = len(windows)
    cut = n // 2
    inner_anchor = cut // 2

    grid = []
    for window, anchor_weight, alpha, refit_every in itertools.product(
            (32, 64, 128), (0.0, 1.0, 4.0, 16.0), (1.0, 10.0, 100.0), (1, 4, 8)):
        knobs = dict(window=window, anchor_weight=anchor_weight, alpha=alpha,
                     refit_every=refit_every)
        episodes = stream(base, windows, scaled_targets, last_prices, target_paths,
                          inner_anchor, cut, THRESHOLD, LEVERAGE, **knobs)
        r = np.asarray([e["net_return"] for e in episodes])
        grid.append({
            "knobs": knobs,
            "tuning_block": {
                "n": int(r.size),
                "net_return": float(np.prod(1.0 + r) - 1.0),
                "sharpe": episode_stats(r, args.stride_bars)["sharpe"],
                "max_drawdown": episode_stats(r, args.stride_bars)["max_drawdown"],
            },
        })
        print(f"w={window:<4} aw={anchor_weight:<5} a={alpha:<5} refit={refit_every:<2} "
              f"-> {grid[-1]['tuning_block']['net_return']:+.4f}", flush=True)

    best = max(grid, key=lambda row: row["tuning_block"]["net_return"])
    knobs = best["knobs"]

    held = stream(base, windows, scaled_targets, last_prices, target_paths,
                  cut, n, THRESHOLD, LEVERAGE, **knobs)
    r_held = np.asarray([e["net_return"] for e in held])
    traded = [e for e in held if e["action"] != 0.0]
    report = {
        "kind": "vanta_adaptive_readout_tuning_v1",
        "protocol": {
            "inner_anchor_episodes": int(inner_anchor),
            "tuning_block_episodes": int(cut - inner_anchor),
            "holdout_episodes": int(n - cut),
            "selection_metric": "net return on the tuning block",
            "feedback": "post-forecast only; the action at i never sees target i",
            "holdout_used_for_selection": False,
        },
        "fixed_policy": {"threshold_scaled": THRESHOLD, "max_leverage": LEVERAGE},
        "grid_size": len(grid),
        "grid": grid,
        "chosen": best,
        "holdout": {
            "episode_stats": episode_stats(r_held, args.stride_bars),
            "sn8_score": sn8_score(held, args.stride_bars),
            "trades": len(traded),
            "hit_rate": float(np.mean([e["correct"] for e in traded])) if traded else 0.0,
            "bootstrap": block_bootstrap(r_held, args.stride_bars),
        },
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"chosen": knobs, "holdout": report["holdout"]["episode_stats"]}, indent=2))


if __name__ == "__main__":
    main()
