"""Structural trend gate and setup detection (Minervini, Qullamaggie, Bonde)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nexus.config import RULES, StrategyRules
from nexus.core.series import Series, adr_percent, atr, feature_vector, high_52w, sma
from nexus.models import PLAYBOOK_FOR, Candidate, Setup


@dataclass(frozen=True)
class Screen:
    passed: bool
    reason: str
    candidate: Candidate | None = None


def trend_gate(s: Series, rules: StrategyRules = RULES) -> str | None:
    """Return the first failed trend-template criterion, or None when the gate is passed."""
    if len(s) < rules.min_history_bars:
        return f"only {len(s)} bars of history"
    close = float(s.close[-1])
    averages = {n: sma(s.close, n) for n in (50, 150, 200)}
    if not close > averages[50] > averages[150] > averages[200]:
        return "moving averages are not stacked (price > 50 > 150 > 200)"
    for n, value in averages.items():
        offset = min(rules.ma_slope_lookback, len(s) - n)
        if value <= sma(s.close, n, offset):
            return f"{n}-day moving average is not rising"
    if close < high_52w(s) * (1 - rules.max_below_52w_high):
        return "too far below the 52-week high"
    if close < float(s.low[-252:].min()) * (1 + rules.min_above_52w_low):
        return "not far enough above the 52-week low"
    return None


def _rvol(s: Series) -> float:
    return float(s.volume[-1]) / max(sma(s.volume, 50, offset=1), 1.0)


def _gap(s: Series) -> float:
    return float(s.open[-1] / s.close[-2] - 1)


def _episodic_pivot(s: Series, r: StrategyRules) -> float | None:
    holds_gap = s.close[-1] >= s.open[-1] * 0.97
    if _gap(s) >= r.ep_min_gap and _rvol(s) >= r.ep_min_rvol and holds_gap:
        return float(s.high[-1])
    return None


def _high_tight_flag(s: Series, r: StrategyRules) -> float | None:
    """A ~100% pole inside eight weeks followed by a shallow 5-20 bar flag near the highs."""
    window = s.high[-25:]
    top = len(s) - len(window) + int(np.argmax(window))
    flag_bars = len(s) - 1 - top
    if not 5 <= flag_bars <= 20:
        return None
    pole_high = float(s.high[top])
    pole_low = float(s.low[max(0, top - 40) : top].min())
    flag_low = float(s.low[top + 1 :].min())
    if pole_high / pole_low - 1 < r.htf_min_pole or 1 - flag_low / pole_high > r.htf_max_pullback:
        return None
    return pole_high if s.close[-1] >= pole_high * 0.88 else None


def _consolidation_breakout(s: Series, r: StrategyRules) -> float | None:
    """A 30%+ advance, a tight 15-bar range, then a close through the range high on volume."""
    base_high, base_low = float(s.high[-16:-1].max()), float(s.low[-16:-1].min())
    prior_low = float(s.low[-76:-16].min())
    tight = (base_high - base_low) / base_high <= r.cb_max_range
    advanced = base_high / prior_low - 1 >= r.cb_min_prior_move
    if tight and advanced and s.close[-1] > base_high and _rvol(s) >= r.cb_min_rvol:
        return base_high
    return None


def _momentum_burst(s: Series, r: StrategyRules) -> float | None:
    """Stockbee burst: range expansion out of a quiet stretch, closing near the high of day."""
    day_range = float(s.high[-1] - s.low[-1])
    strong_close = day_range > 0 and (s.close[-1] - s.low[-1]) / day_range >= 0.7
    expansion = day_range > float((s.high[-8:-1] - s.low[-8:-1]).max())
    quiet = abs(float(s.close[-2] / s.close[-7] - 1)) <= 0.05
    gain = float(s.close[-1] / s.close[-2] - 1)
    volume = s.volume[-1] > s.volume[-2] and _rvol(s) >= r.mb_min_rvol
    if gain >= r.mb_min_gain and volume and strong_close and expansion and quiet:
        return float(s.high[-1])
    return None


def _volatility_contraction(s: Series, r: StrategyRules) -> float | None:
    """Three successively shallower 15-bar contractions on drying volume, coiled under a pivot."""
    depths = []
    for start, end in ((-45, -30), (-30, -15), (-15, None)):
        high, low = float(s.high[start:end].max()), float(s.low[start:end].min())
        depths.append((high - low) / high)
    pivot = float(s.high[-15:].max())
    contracting = all(b <= a * r.vcp_contraction_ratio for a, b in zip(depths, depths[1:], strict=False))
    dry = sma(s.volume, 10) < sma(s.volume, 50)
    coiled = 0 <= 1 - s.close[-1] / pivot <= r.vcp_max_below_pivot
    if depths[0] <= r.vcp_max_first_depth and depths[2] <= r.vcp_max_last_depth and contracting and dry and coiled:
        return pivot
    return None


# Most specific first: a series matching several setups is assigned to exactly one playbook.
_DETECTORS = (
    (Setup.EP, _episodic_pivot),
    (Setup.HTF, _high_tight_flag),
    (Setup.CB, _consolidation_breakout),
    (Setup.MB, _momentum_burst),
    (Setup.VCP, _volatility_contraction),
)


def screen(s: Series, rules: StrategyRules = RULES) -> Screen:
    failed = trend_gate(s, rules)
    if failed:
        return Screen(False, f"trend gate: {failed}")
    adr = adr_percent(s)
    for setup, detect in _DETECTORS:
        pivot = detect(s, rules)
        if pivot is None:
            continue
        playbook = PLAYBOOK_FOR[setup]
        if playbook == "qullamaggie" and adr < rules.qullamaggie_min_adr_pct:
            return Screen(False, f"{setup}: ADR {adr:.1f}% is below the Qullamaggie volatility filter")
        return Screen(
            True,
            f"{setup} detected",
            Candidate(
                ticker=s.ticker,
                setup=setup,
                playbook=playbook,
                market_date=s.dates[-1],
                close=round(float(s.close[-1]), 2),
                pivot=round(pivot, 2),
                low_of_day=round(float(s.low[-1]), 2),
                atr=round(atr(s), 4),
                adr_percent=round(adr, 2),
                rvol=round(_rvol(s), 2),
                gap_percent=round(_gap(s) * 100, 2),
                pct_below_52w_high=round((1 - float(s.close[-1]) / high_52w(s)) * 100, 2),
                features=feature_vector(s, pivot),
            ),
        )
    return Screen(False, "passed the trend gate but no setup is active")
