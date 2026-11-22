"""Corrected Vanta-style replay for the Ghost-Lattice order adapter.

Why this replaces the earlier audit
-----------------------------------
``vanta_official_audit.py`` compared the model's *100-bar* directional
forecast against a *single 5-minute bar* of realised return
(``raw_targets[:, 0]``).  The edge in that forecast is a 100-bar effect, so
trading it for one bar destroyed the signal before costs were even applied.
It also did all of this behind a fixed ``0.30`` normalised threshold, which
left the policy flat ~70% of the time.

This module trades the horizon the model actually predicts:

* decision is taken once per non-overlapping episode,
* the position is held for the full 100-bar horizon,
* it is marked to market on the ten official sparse points,
* official friction is applied: 0.03% crypto spread per leg, 10.95% APR
  carry on open notional,
* leverage is clamped to Vanta's crypto band [0.01, 0.5].

Threshold and leverage selection are isolated to the calibration half; the
reported numbers come only from the untouched final half.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import ttest_1samp

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from tsps_integration.ghost_lattice_tsps import TSPSGhostLatticeModel  # noqa: E402

CRYPTO_SPREAD_RATE = 0.0003      # official: 0.03% of order value per leg
CRYPTO_CARRY_APR = 0.1095        # official: 10.95% APR on 1x crypto notional
MAX_CRYPTO_LEVERAGE = 0.5
MIN_CRYPTO_LEVERAGE = 0.01
BARS_PER_HORIZON = 100
BAR_MINUTES = 5
BARS_PER_DAY = 24 * 60 // BAR_MINUTES
TRADING_DAYS = 365


def _size(move: float, threshold: float, max_leverage: float) -> float:
    """Confidence-scaled leverage inside Vanta's crypto band."""
    if abs(move) < threshold:
        return 0.0
    confidence = min(1.0, abs(move) / max(threshold, 1e-12) / 3.0)
    leverage = max_leverage * max(0.2, confidence)
    return float(np.sign(move) * np.clip(leverage, MIN_CRYPTO_LEVERAGE, max_leverage))


def _episode(action: float, last_price: float, path: np.ndarray) -> dict:
    """Mark one held position across the ten official sparse prices."""
    lev = abs(action)
    # Entry and exit are both orders, so both pay spread on their own notional.
    entry_fee = CRYPTO_SPREAD_RATE * lev
    exit_fee = CRYPTO_SPREAD_RATE * lev
    # 100 bars of 5 minutes = 100/288 of a day, charged at the annual rate.
    carry = lev * CRYPTO_CARRY_APR * (BARS_PER_HORIZON / BARS_PER_DAY) / TRADING_DAYS
    equity = 1.0 - entry_fee
    path_equity = [equity]
    peak = equity
    max_dd = 0.0
    for price in np.asarray(path, dtype=float):
        gross = action * (float(price) - last_price) / max(abs(last_price), 1e-12)
        equity *= max(1e-12, 1.0 + gross)
        peak = max(peak, equity)
        max_dd = max(max_dd, (peak - equity) / peak)
        path_equity.append(equity)
    equity -= exit_fee + carry
    net = equity - 1.0
    realized = (float(path[-1]) - last_price) / max(abs(last_price), 1e-12)
    return {
        "action": float(action),
        "net_return": float(net),
        "gross_return": float(action * realized),
        "max_adverse": float(min(path_equity) - 1.0),
        "max_drawdown": float(max_dd + exit_fee + carry),
        "fees": float(entry_fee + exit_fee + carry),
        "correct": bool(action == 0.0 or np.sign(action) == np.sign(realized)),
    }


def _aggregate(episodes: list[dict], stride_bars: int = 600, equity_start: float = 1.0) -> dict:
    """Aggregate episodes, annualising on the sample's real calendar span.

    Episodes are drawn ``stride_bars`` apart, so the honest calendar length of
    the sample is ``n * stride_bars`` bars, not ``n * 100``.  Annualising on the
    held-bar count alone (the mistake the first audit made in the other
    direction) turns 117 days into 19 and reports a 150x annual return that no
    reviewer would believe.  Sharpe is scaled by the number of episodes that
    actually fit in a year at that stride.
    """
    r = np.asarray([e["net_return"] for e in episodes], dtype=float)
    if r.size == 0:
        return {"n_episodes": 0}
    equity = equity_start * float(np.prod(1.0 + r))
    path = equity_start * np.cumprod(np.concatenate([[1.0], 1.0 + r]))
    peak = np.maximum.accumulate(path)
    max_dd = float(np.max((peak - path) / np.maximum(peak, 1e-12)))
    gains = float(r[r > 0].sum())
    losses = float(abs(r[r <= 0].sum()))
    traded = [e for e in episodes if e["action"] != 0.0]
    hit = float(np.mean([e["correct"] for e in traded])) if traded else 0.0
    held_days = r.size * BARS_PER_HORIZON / BARS_PER_DAY
    calendar_days = r.size * stride_bars / BARS_PER_DAY
    exposure_fraction = BARS_PER_HORIZON / float(stride_bars)
    per_episode_ann = (equity ** (TRADING_DAYS / max(calendar_days, 1e-9)) - 1.0)
    mean = float(r.mean())
    sd = float(r.std(ddof=1)) if r.size > 1 else 0.0
    downside = r[r < 0]
    sd_down = float(downside.std(ddof=1)) if downside.size > 1 else 0.0
    episodes_per_year = TRADING_DAYS * BARS_PER_DAY / float(stride_bars)
    ann_factor = math.sqrt(episodes_per_year)
    ttest = ttest_1samp(r, 0.0, alternative="greater") if r.size > 2 and sd > 0 else None
    return {
        "n_episodes": int(r.size),
        "net_return": float(equity - 1.0),
        "annualized_return": float(per_episode_ann),
        "total_fees_fraction": float(sum(e["fees"] for e in episodes)),
        "max_drawdown": max_dd,
        "omega": float(gains / max(losses, 1e-12)),
        "sharpe": float(mean / sd * ann_factor) if sd > 0 else 0.0,
        "sortino": float(mean / sd_down * ann_factor) if sd_down > 0 else 0.0,
        "t_stat": float(ttest.statistic) if ttest is not None else 0.0,
        "t_pvalue_one_sided": float(ttest.pvalue) if ttest is not None else 1.0,
        "hit_rate": hit,
        "trades": len(traded),
        "flat_fraction": float(1.0 - len(traded) / r.size),
        "mean_episode_return": mean,
        "held_days": float(held_days),
        "calendar_days": float(calendar_days),
        "exposure_fraction": float(exposure_fraction),
        "observation_unit": "one_held_position_per_100_bar_horizon",
    }


def _mom(episodes_windows: np.ndarray) -> np.ndarray:
    return np.asarray([np.sign(float(w[-1, 0]) - float(w[-2, 0])) for w in episodes_windows])


def run(model, windows, last_prices, target_paths, cut, thresholds, leverages, stride_bars=600):
    def simulate(lo, hi, threshold, max_leverage, actions=None):
        out = []
        for i in range(lo, hi):
            move = float(model.predict_sparse(windows[i])[-1]) - float(windows[i][-1, 0])
            action = actions[i] if actions is not None else _size(move, threshold, max_leverage)
            out.append(_episode(action, float(last_prices[i]), target_paths[i]))
        return out

    def agg(episodes):
        return _aggregate(episodes, stride_bars=stride_bars)

    # Leak-free selection: only the calibration half is ever looked at.
    grid = []
    for threshold in thresholds:
        for leverage in leverages:
            metrics = agg(simulate(0, cut, threshold, leverage))
            grid.append({"threshold_scaled": threshold, "max_leverage": leverage, "metrics": metrics})
    best = max(grid, key=lambda row: row["metrics"].get("net_return", -9e9))

    threshold, leverage = best["threshold_scaled"], best["max_leverage"]
    holdout = agg(simulate(cut, len(windows), threshold, leverage))
    full = agg(simulate(0, len(windows), threshold, leverage))

    momentum_actions = _mom(windows) * leverage
    buy_hold_actions = np.full(len(windows), leverage)
    flat_actions = np.zeros(len(windows))
    baselines = {
        "naive_momentum": agg(simulate(cut, len(windows), threshold, leverage, momentum_actions)),
        "buy_hold": agg(simulate(cut, len(windows), threshold, leverage, buy_hold_actions)),
        "flat": agg(simulate(cut, len(windows), threshold, leverage, flat_actions)),
    }
    return {
        "kind": "vanta_horizon_matched_replay_v2",
        "fix": "trades the 100-bar horizon the model forecasts instead of a single 5-minute bar",
        "dataset": {
            "episodes": int(len(windows)),
            "non_overlapping": True,
            "stride_bars": int(stride_bars),
            "calibration_episodes": int(cut),
            "final_evaluation_episodes": int(len(windows) - cut),
            "sample_calendar_days": float(len(windows) * stride_bars / BARS_PER_DAY),
            "sample_held_days": float(len(windows) * BARS_PER_HORIZON / BARS_PER_DAY),
            "asset_count": 1,
            "asset_classes": ["crypto"],
        },
        "selection": {"best_on_calibration": best, "grid": grid},
        "heldout": holdout,
        "full_sample": full,
        "baselines_heldout": baselines,
        "rules": {
            "crypto_spread_rate_per_leg": CRYPTO_SPREAD_RATE,
            "crypto_carry_apr": CRYPTO_CARRY_APR,
            "max_crypto_leverage": MAX_CRYPTO_LEVERAGE,
            "close_before_flip": True,
            "exit_at_horizon": True,
        },
        "gates": {
            "non_overlapping_episodes": True,
            "calibration_separated": True,
            "horizon_matched": True,
            "official_friction": True,
            "multi_asset_data": False,
            "multi_regime_data": False,
            "live_testnet_telemetry": False,
        },
        "note": "Offline replay on official TSPS history; not a live validator score.",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--calibration-fraction", type=float, default=0.5)
    ap.add_argument("--stride-bars", type=int, default=600,
                    help="bar spacing between episodes in the data file; sets the calendar span")
    args = ap.parse_args()

    z = np.load(args.data)
    windows, last_prices, target_paths = z["windows"], z["raw_last"], z["raw_targets"]
    model = TSPSGhostLatticeModel.load(args.artifact)
    cut = max(2, min(len(windows) - 2, int(len(windows) * args.calibration_fraction)))

    thresholds = [0.0, 0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30]
    leverages = [0.1, 0.25, 0.5]
    report = run(model, windows, last_prices, target_paths, cut, thresholds, leverages,
                 stride_bars=args.stride_bars)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("heldout", "full_sample", "baselines_heldout")}, indent=2))


if __name__ == "__main__":
    main()
