"""Walk-forward signal extraction and event-driven simulation over the historical database."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date
from typing import Any

from nexus.config import RULES, StrategyRules
from nexus.core.screening import screen
from nexus.core.series import Series

SIGNAL_COOLDOWN_BARS = 20


def extract_patterns(s: Series, rules: StrategyRules = RULES) -> list[dict[str, Any]]:
    """Run today's screener over history. Each step sees only the bars up to that day; forward
    returns are attached afterwards, and only where a full 20-session future exists."""
    patterns, i = [], rules.min_history_bars
    while i <= len(s) - 20:
        match = screen(s.upto(i), rules).candidate
        if match is None:
            i += 1
            continue
        entry = float(s.close[i - 1])
        ret5 = float(s.close[i - 1 + 5]) / entry - 1
        ret20 = float(s.close[i - 1 + 20]) / entry - 1
        patterns.append({
            "pattern_id": f"{s.ticker}-{s.dates[i - 1].isoformat()}-{match.setup}",
            "ticker": s.ticker,
            "setup_type": str(match.setup),
            "breakout_date": s.dates[i - 1].isoformat(),
            "resolved_date": s.dates[i - 1 + 20].isoformat(),
            "adr_pct": match.adr_percent,
            "ret_5d": ret5,
            "ret_20d": ret20,
            "success": ret5 > 0,
            "vector": match.features,
        })
        i += SIGNAL_COOLDOWN_BARS
    return patterns


@dataclass(frozen=True)
class BacktestResult:
    trades: int
    win_rate: float
    payoff_ratio: float
    expectancy_r: float


def simulate_trade(s: Series, signal_day: date, rules: StrategyRules = RULES) -> float | None:
    """Return of one trade: buy the next open, 5% hard stop (gaps fill at the open), time exit."""
    i = s.dates.index(signal_day) + 1
    last = i + rules.backtest_horizon_days - 1
    if last >= len(s):
        return None
    entry = float(s.open[i])
    stop = entry * (1 - rules.hard_stop_pct)
    for j in range(i, last + 1):
        if s.low[j] <= stop:
            fill = min(stop, float(s.open[j])) if j > i else stop
            return fill / entry - 1
    return float(s.close[last]) / entry - 1


def run_backtest(
    signals: Iterable[tuple[str, date]], history: Mapping[str, Series], rules: StrategyRules = RULES
) -> BacktestResult:
    returns = [
        r for ticker, day in signals
        if ticker in history and (r := simulate_trade(history[ticker], day, rules)) is not None
    ]
    if not returns:
        return BacktestResult(0, 0.0, 0.0, 0.0)
    wins = [r for r in returns if r > 0]
    losses = [-r for r in returns if r <= 0]
    average_win = sum(wins) / len(wins) if wins else 0.0
    average_loss = sum(losses) / len(losses) if losses else 0.0
    return BacktestResult(
        trades=len(returns),
        win_rate=round(len(wins) / len(returns), 4),
        # No losing trades means the ratio is undefined; report the win in R rather than infinity.
        payoff_ratio=round(average_win / (average_loss or rules.hard_stop_pct), 2),
        expectancy_r=round(sum(returns) / len(returns) / rules.hard_stop_pct, 3),
    )
