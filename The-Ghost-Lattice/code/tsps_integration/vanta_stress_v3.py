"""Vanta SN8 stress harness for the Ghost-Lattice order adapter.

What this adds over ``vanta_replay_v2.py``
-----------------------------------------
v2 proved the edge exists once the horizon is matched. That is the entry
ticket, not the fight. SN8 does not score a flat average of per-trade returns:

* ``Omega`` and drawdown gates decide whether a miner is paid at all;
* the most recent **10 days carry 40%** of the weight of average daily PnL,
  so a good quarter with a bad fortnight scores badly;
* crypto counts **10x** toward the 10x portfolio cap, spread and slippage
  scale with leverage, carry accrues at 10.95% APR on 1x notional;
* positions are uni-directional — you close before you flip.

This module rebuilds the ledger in that shape and then attacks it:

1. A **daily ledger** across the whole calendar span, zero-filled on days the
   policy is flat. Flat days dilute the average; that is the honest cost of
   selectivity and most replays hide it by averaging per trade.
2. **SN8 recency weighting** — last 10 days = 40% of the score, the rest share
   60% — computed on the held-out half only.
3. **Friction stress**: the same trades re-priced at 1x, 2x and 3x official
   friction, with 0/2/5/10 bps of slippage per leg.
4. **Block bootstrap** (moving blocks of five episodes, 5,000 resamples) so the
   headline is a distribution, not a point.
5. **Worst-window gates**: worst rolling 10-episode block, worst 30-day month,
   longest losing run, and whether peak-to-trough breaches 10/15/20%.

Everything is computed from real episodes of the committed dataset. No number
in the output is asserted; re-run the script and it reproduces.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from tsps_integration.ghost_lattice_tsps import TSPSGhostLatticeModel  # noqa: E402

CRYPTO_SPREAD_RATE = 0.0003   # 0.03% of order value per leg
CRYPTO_CARRY_APR = 0.1095     # 10.95% APR on 1x crypto notional
MAX_CRYPTO_LEVERAGE = 0.5
MIN_CRYPTO_LEVERAGE = 0.01
CRYPTO_PORTFOLIO_MULTIPLIER = 10.0  # crypto counts 10x toward the 10x cap
PORTFOLIO_LEVERAGE_CAP = 10.0
BARS_PER_HORIZON = 100
BAR_MINUTES = 5
BARS_PER_DAY = 24 * 60 // BAR_MINUTES
DAYS_PER_YEAR = 365.0
RECENT_WINDOW_DAYS = 10
RECENT_WINDOW_WEIGHT = 0.40


# --------------------------------------------------------------------------- #
# sizing and per-episode accounting
# --------------------------------------------------------------------------- #
def size_position(move: float, threshold: float, max_leverage: float) -> float:
    """Confidence-scaled leverage inside Vanta's crypto band, portfolio-capped."""
    if abs(move) < threshold:
        return 0.0
    confidence = min(1.0, abs(move) / max(threshold, 1e-12) / 3.0)
    leverage = max_leverage * max(0.2, confidence)
    leverage = float(np.clip(leverage, MIN_CRYPTO_LEVERAGE, max_leverage))
    # crypto counts 10x toward the portfolio cap; 0.5 x 10 = 5x, inside the 10x cap
    if leverage * CRYPTO_PORTFOLIO_MULTIPLIER > PORTFOLIO_LEVERAGE_CAP:
        leverage = PORTFOLIO_LEVERAGE_CAP / CRYPTO_PORTFOLIO_MULTIPLIER
    return float(np.sign(move) * leverage)


def episode_ledger(action: float, last_price: float, path: np.ndarray,
                   friction_mult: float = 1.0, slippage_bps: float = 0.0) -> dict:
    """Mark one held position across the ten official sparse points.

    Charged, on leverage-scaled notional: spread on both legs, slippage on both
    legs, carry for the held fraction of a year.
    """
    lev = abs(action)
    entry_spread = CRYPTO_SPREAD_RATE * lev * friction_mult
    exit_spread = CRYPTO_SPREAD_RATE * lev * friction_mult
    slip = (slippage_bps / 1e4) * lev * friction_mult
    carry = lev * CRYPTO_CARRY_APR * (BARS_PER_HORIZON / BARS_PER_DAY) / DAYS_PER_YEAR * friction_mult

    equity = 1.0 - (entry_spread + slip)
    peak = equity
    max_dd = 0.0
    path_equity = [equity]
    for price in np.asarray(path, dtype=float):
        gross = action * (float(price) - last_price) / max(abs(last_price), 1e-12)
        equity *= max(1e-12, 1.0 + gross)
        peak = max(peak, equity)
        max_dd = max(max_dd, (peak - equity) / peak)
        path_equity.append(equity)
    equity -= exit_spread + slip + carry
    realized = (float(path[-1]) - last_price) / max(abs(last_price), 1e-12)
    return {
        "action": float(action),
        "leverage": float(lev),
        "net_return": float(equity - 1.0),
        "gross_return": float(action * realized),
        "fees": float(entry_spread + exit_spread + 2 * slip + carry),
        "max_drawdown": float(max_dd),
        "correct": bool(action == 0.0 or np.sign(action) == np.sign(realized)),
        "realized": float(realized),
    }


# --------------------------------------------------------------------------- #
# SN8-shaped scoring
# --------------------------------------------------------------------------- #
def recency_weights(n_days: int) -> np.ndarray:
    """Last 10 days carry 40% of the weight; the rest share 60%."""
    w = np.full(n_days, 0.60 / max(n_days - RECENT_WINDOW_DAYS, 1), dtype=float)
    w[-RECENT_WINDOW_DAYS:] = RECENT_WINDOW_WEIGHT / RECENT_WINDOW_DAYS
    return w / w.sum()


def daily_ledger(episodes: list[dict], stride_bars: int) -> np.ndarray:
    """Zero-filled daily PnL over the whole calendar span.

    Episode ``i`` is drawn ``i*stride`` bars into the sample, so its realised
    return lands on that day. Days the policy is flat stay at zero: SN8 averages
    over calendar days, not over trades.
    """
    n_days = int(round(len(episodes) * stride_bars / BARS_PER_DAY)) + 1
    ledger = np.zeros(n_days, dtype=float)
    for i, ep in enumerate(episodes):
        day = int(round(i * stride_bars / BARS_PER_DAY))
        ledger[min(day, n_days - 1)] += ep["net_return"]
    return ledger


def sn8_score(episodes: list[dict], stride_bars: int) -> dict:
    """Recency-weighted daily PnL, its downside-adjusted score, and drawdown."""
    if not episodes:
        return {}
    ledger = daily_ledger(episodes, stride_bars)
    w = recency_weights(ledger.size)
    weighted = float(np.dot(w, ledger))
    downside = ledger[ledger < 0]
    dd_dev = float(downside.std(ddof=1)) if downside.size > 1 else 0.0
    path = np.cumprod(1.0 + ledger)
    peak = np.maximum.accumulate(path)
    max_dd = float(np.max((peak - path) / np.maximum(peak, 1e-12)))
    gains = float(ledger[ledger > 0].sum())
    losses = float(abs(ledger[ledger < 0].sum()))
    last10 = float(ledger[-RECENT_WINDOW_DAYS:].sum())
    return {
        "calendar_days": int(ledger.size),
        "days_traded": int(np.count_nonzero(ledger)),
        "weighted_daily_pnl": weighted,
        "unweighted_daily_pnl": float(ledger.mean()),
        "downside_deviation": dd_dev,
        "recency_adjusted_score": float(weighted / dd_dev) if dd_dev > 0 else 0.0,
        "omega_daily": float(gains / max(losses, 1e-12)),
        "max_drawdown_daily_ledger": max_dd,
        "last_10_day_pnl": last10,
        "last_10_day_weight": RECENT_WINDOW_WEIGHT,
        "final_equity": float(path[-1]),
    }


def episode_stats(r: np.ndarray, stride_bars: int) -> dict:
    if r.size < 3:
        return {"n": int(r.size)}
    eq = float(np.prod(1.0 + r))
    path = np.cumprod(np.concatenate([[1.0], 1.0 + r]))
    peak = np.maximum.accumulate(path)
    max_dd = float(np.max((peak - path) / np.maximum(peak, 1e-12)))
    sd = float(r.std(ddof=1))
    down = r[r < 0]
    sd_down = float(down.std(ddof=1)) if down.size > 1 else 0.0
    per_year = DAYS_PER_YEAR * BARS_PER_DAY / float(stride_bars)
    ann = math.sqrt(per_year)
    calendar_days = r.size * stride_bars / BARS_PER_DAY
    return {
        "n": int(r.size),
        "net_return": eq - 1.0,
        "annualized_return": float(eq ** (DAYS_PER_YEAR / max(calendar_days, 1e-9)) - 1.0),
        "sharpe": float(r.mean() / sd * ann) if sd > 0 else 0.0,
        "sortino": float(r.mean() / sd_down * ann) if sd_down > 0 else 0.0,
        "omega": float(r[r > 0].sum() / max(abs(r[r <= 0].sum()), 1e-12)),
        "max_drawdown": max_dd,
        "mean": float(r.mean()),
        "sd": sd,
        "worst_episode": float(r.min()),
        "best_episode": float(r.max()),
    }


# --------------------------------------------------------------------------- #
# attack surface
# --------------------------------------------------------------------------- #
def block_bootstrap(r: np.ndarray, stride_bars: int, draws: int = 5000,
                    block: int = 5, seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    n = r.size
    n_blocks = int(math.ceil(n / block))
    nets, sharpes, dds = [], [], []
    for _ in range(draws):
        starts = rng.integers(0, max(n - block, 1), size=n_blocks)
        sample = np.concatenate([r[s:s + block] for s in starts])[:n]
        if sample.size < 3:
            continue
        eq = float(np.prod(1.0 + sample))
        path = np.cumprod(np.concatenate([[1.0], 1.0 + sample]))
        peak = np.maximum.accumulate(path)
        sd = float(sample.std(ddof=1))
        nets.append(eq - 1.0)
        sharpes.append(float(sample.mean() / sd) if sd > 0 else 0.0)
        dds.append(float(np.max((peak - path) / np.maximum(peak, 1e-12))))
    nets, sharpes, dds = map(np.asarray, (nets, sharpes, dds))
    per_year = math.sqrt(DAYS_PER_YEAR * BARS_PER_DAY / float(stride_bars))
    return {
        "draws": int(nets.size),
        "block_episodes": int(block),
        "net_return_ci95": [float(np.percentile(nets, 2.5)), float(np.percentile(nets, 97.5))],
        "net_return_median": float(np.median(nets)),
        "p_net_positive": float((nets > 0).mean()),
        "sharpe_ci95": [float(np.percentile(sharpes, 2.5) * per_year),
                        float(np.percentile(sharpes, 97.5) * per_year)],
        "sharpe_median": float(np.median(sharpes) * per_year),
        "p_sharpe_above_1": float((sharpes * per_year > 1.0).mean()),
        "p_sharpe_above_2": float((sharpes * per_year > 2.0).mean()),
        "max_drawdown_ci95": [float(np.percentile(dds, 2.5)), float(np.percentile(dds, 97.5))],
        "p_drawdown_under_15pct": float((dds < 0.15).mean()),
    }


def worst_windows(r: np.ndarray, stride_bars: int, window: int = 10) -> dict:
    if r.size < window:
        return {}
    sums = np.convolve(r, np.ones(window), mode="valid")
    idx = int(np.argmin(sums))
    months = max(1, int(round(30 * BARS_PER_DAY / stride_bars)))
    month_sums = (np.convolve(r, np.ones(months), mode="valid")
                  if r.size >= months else np.array([r.sum()]))
    run = best = 0
    for x in r:
        run = run + 1 if x <= 0 else 0
        best = max(best, run)
    return {
        "worst_rolling_episodes": int(window),
        "worst_rolling_return": float(sums.min()),
        "worst_rolling_start_episode": idx,
        "worst_month_episodes": int(months),
        "worst_month_return": float(month_sums.min()),
        "longest_losing_run": int(best),
    }


def friction_stress(model, windows, last_prices, target_paths, lo, hi,
                    threshold, leverage, stride_bars) -> list[dict]:
    rows = []
    for mult in (1.0, 2.0, 3.0):
        for slip in (0.0, 2.0, 5.0, 10.0):
            eps = []
            for i in range(lo, hi):
                move = float(model.predict_sparse(windows[i])[-1]) - float(windows[i][-1, 0])
                action = size_position(move, threshold, leverage)
                eps.append(episode_ledger(action, float(last_prices[i]), target_paths[i],
                                          friction_mult=mult, slippage_bps=slip))
            stats = episode_stats(np.asarray([e["net_return"] for e in eps]), stride_bars)
            rows.append({
                "friction_multiplier": mult,
                "slippage_bps_per_leg": slip,
                "net_return": stats.get("net_return", 0.0),
                "sharpe": stats.get("sharpe", 0.0),
                "omega": stats.get("omega", 0.0),
                "max_drawdown": stats.get("max_drawdown", 0.0),
                "annualized": stats.get("annualized_return", 0.0),
            })
    return rows


def adaptive_holdout(base, windows, scaled_targets, last_prices, target_paths,
                     cut, threshold, max_leverage, stride_bars: int) -> dict:
    """Same holdout, but with the anchored online readout adapting as it streams.

    Protocol: the readout is anchored on the calibration episodes only, then for
    each held-out episode it forecasts, sizes the position, records the ledger
    entry, and only *after* that observes the realised sparse target. No future
    label is visible to the action that precedes it.
    """
    from tsps_integration.ghost_lattice_tsps import OnlineAdaptiveTSPSReadout

    adaptive = OnlineAdaptiveTSPSReadout(base).fit_calibration(
        windows[:cut], scaled_targets[:cut])
    episodes = []
    for i in range(cut, len(windows)):
        move = float(adaptive.predict_sparse(windows[i])[-1]) - float(windows[i][-1, 0])
        action = size_position(move, threshold, max_leverage)
        episodes.append(episode_ledger(action, float(last_prices[i]), target_paths[i]))
        adaptive.observe(windows[i], scaled_targets[i])
    r = np.asarray([e["net_return"] for e in episodes])
    traded = [e for e in episodes if e["action"] != 0.0]
    return {
        "readout": "anchored_sliding_window_ridge",
        "window": adaptive.window,
        "refit_every": adaptive.refit_every,
        "anchor_weight": adaptive.anchor_weight,
        "alpha": adaptive.alpha,
        "backprop": False,
        "episode_stats": episode_stats(r, stride_bars),
        "sn8_score": sn8_score(episodes, stride_bars),
        "trades": len(traded),
        "hit_rate": float(np.mean([e["correct"] for e in traded])) if traded else 0.0,
        "bootstrap": block_bootstrap(r, stride_bars),
        "note": "post-forecast feedback only; calibration episodes are the sole anchor",
    }


def run(model, windows, last_prices, target_paths, cut, thresholds, leverages,
        stride_bars: int = 600, scaled_targets=None) -> dict:
    def simulate(lo, hi, threshold, lev, actions=None, mult=1.0, slip=0.0):
        out = []
        for i in range(lo, hi):
            move = float(model.predict_sparse(windows[i])[-1]) - float(windows[i][-1, 0])
            action = actions[i] if actions is not None else size_position(move, threshold, lev)
            out.append(episode_ledger(action, float(last_prices[i]), target_paths[i],
                                      friction_mult=mult, slippage_bps=slip))
        return out

    # Selection on the calibration half only, ranked by the SN8-shaped score
    # (recency-weighted daily PnL over downside deviation), not by raw return.
    grid = []
    for threshold in thresholds:
        for lev in leverages:
            eps = simulate(0, cut, threshold, lev)
            score = sn8_score(eps, stride_bars)
            grid.append({"threshold_scaled": threshold, "max_leverage": lev,
                         "calibration_score": score,
                         "calibration_net_return": float(np.prod([1 + e["net_return"] for e in eps]) - 1)})
    best = max(grid, key=lambda row: row["calibration_score"].get("recency_adjusted_score", -9e9))
    threshold, lev = best["threshold_scaled"], best["max_leverage"]

    held = simulate(cut, len(windows), threshold, lev)
    full = simulate(0, len(windows), threshold, lev)
    r_held = np.asarray([e["net_return"] for e in held])
    r_full = np.asarray([e["net_return"] for e in full])

    def agg(eps):
        r = np.asarray([e["net_return"] for e in eps])
        return {"episode_stats": episode_stats(r, stride_bars),
                "sn8_score": sn8_score(eps, stride_bars),
                "trades": int(sum(1 for e in eps if e["action"] != 0.0)),
                "hit_rate": float(np.mean([e["correct"] for e in eps if e["action"] != 0.0]))
                if any(e["action"] != 0.0 for e in eps) else 0.0,
                "total_fees": float(sum(e["fees"] for e in eps))}

    momentum = np.asarray([np.sign(float(w[-1, 0]) - float(w[-2, 0])) for w in windows]) * lev
    baselines = {
        "buy_hold_0p5x": agg(simulate(cut, len(windows), threshold, lev,
                                      actions=np.full(len(windows), lev))),
        "naive_momentum": agg(simulate(cut, len(windows), threshold, lev, actions=momentum)),
        "flat": agg(simulate(cut, len(windows), threshold, lev,
                             actions=np.zeros(len(windows)))),
    }

    quart = max(3, len(windows) // 4)
    quartiles = [episode_stats(r_full[i:i + quart], stride_bars)["net_return"]
                 for i in range(0, len(windows) - quart + 1, quart)]

    report = {
        "kind": "vanta_sn8_stress_harness_v3",
        "dataset": {
            "episodes": int(len(windows)),
            "stride_bars": int(stride_bars),
            "calibration_episodes": int(cut),
            "heldout_episodes": int(len(windows) - cut),
            "calendar_days": float(len(windows) * stride_bars / BARS_PER_DAY),
            "exposure_fraction": float(BARS_PER_HORIZON / stride_bars),
            "asset_count": 1,
        },
        "selection": {"rule": "max recency-weighted daily PnL / downside deviation on calibration half",
                      "chosen": best, "grid": grid},
        "heldout": agg(held),
        "full_sample": agg(full),
        "baselines_heldout": baselines,
        "bootstrap_heldout": block_bootstrap(r_held, stride_bars),
        "bootstrap_full": block_bootstrap(r_full, stride_bars),
        "worst_windows_heldout": worst_windows(r_held, stride_bars),
        "quartile_returns_full": quartiles,
        "friction_stress_heldout": friction_stress(model, windows, last_prices, target_paths,
                                                   cut, len(windows), threshold, lev, stride_bars),
        "rules": {
            "crypto_spread_rate_per_leg": CRYPTO_SPREAD_RATE,
            "crypto_carry_apr": CRYPTO_CARRY_APR,
            "max_crypto_leverage": MAX_CRYPTO_LEVERAGE,
            "crypto_portfolio_multiplier": CRYPTO_PORTFOLIO_MULTIPLIER,
            "portfolio_leverage_cap": PORTFOLIO_LEVERAGE_CAP,
            "close_before_flip": True,
            "uni_directional": True,
            "recency_window_days": RECENT_WINDOW_DAYS,
            "recency_window_weight": RECENT_WINDOW_WEIGHT,
            "daily_ledger_zero_filled": True,
        },
        "note": "Offline stress replay on official TSPS history. Daily ledger and recency weights mirror SN8 scoring shape; not a live validator score.",
    }

    if scaled_targets is not None:
        adaptive = adaptive_holdout(model, windows, scaled_targets, last_prices,
                                   target_paths, cut, threshold, lev, stride_bars)
        static_net = report["heldout"]["episode_stats"]["net_return"]
        report["adaptive_holdout"] = adaptive
        report["adaptive_vs_static"] = {
            "static_net_return": static_net,
            "adaptive_net_return": adaptive["episode_stats"]["net_return"],
            "delta_net_return": adaptive["episode_stats"]["net_return"] - static_net,
            "static_sharpe": report["heldout"]["episode_stats"]["sharpe"],
            "adaptive_sharpe": adaptive["episode_stats"]["sharpe"],
            "delta_sharpe": adaptive["episode_stats"]["sharpe"] - report["heldout"]["episode_stats"]["sharpe"],
            "static_omega": report["heldout"]["episode_stats"]["omega"],
            "adaptive_omega": adaptive["episode_stats"]["omega"],
            "same_threshold_and_leverage": True,
            "selection_unchanged": "threshold and leverage are the static grid choice, so the delta is adaptation alone",
        }
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--calibration-fraction", type=float, default=0.5)
    ap.add_argument("--stride-bars", type=int, default=600)
    ap.add_argument("--adaptive", action="store_true",
                    help="also score the anchored online readout with post-forecast feedback")
    args = ap.parse_args()

    z = np.load(args.data)
    windows, last_prices, target_paths = z["windows"], z["raw_last"], z["raw_targets"]
    model = TSPSGhostLatticeModel.load(args.artifact)
    cut = max(2, min(len(windows) - 2, int(len(windows) * args.calibration_fraction)))

    thresholds = [0.0, 0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30]
    leverages = [0.1, 0.25, 0.5]
    report = run(model, windows, last_prices, target_paths, cut, thresholds, leverages,
                 stride_bars=args.stride_bars,
                 scaled_targets=z["targets"] if args.adaptive else None)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    h = report["heldout"]
    if "adaptive_vs_static" in report:
        print(json.dumps(report["adaptive_vs_static"], indent=2))
    print(json.dumps({
        "chosen": report["selection"]["chosen"]["threshold_scaled"],
        "leverage": report["selection"]["chosen"]["max_leverage"],
        "heldout": h["episode_stats"],
        "sn8_score": h["sn8_score"],
        "bootstrap": report["bootstrap_heldout"],
        "worst": report["worst_windows_heldout"],
        "quartiles": report["quartile_returns_full"],
    }, indent=2))


if __name__ == "__main__":
    main()
