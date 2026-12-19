"""Open-position rules: stops, time-stops, trailing exits, trims and pyramiding."""

from __future__ import annotations

import math

from nexus.config import RULES, StrategyRules
from nexus.core.risk import RiskRejection, plan_add_on
from nexus.core.series import Series, sma
from nexus.models import LifecycleAction, LifecycleAlert, Portfolio, Position


def evaluate_position(
    p: Position, s: Series, price: float, portfolio: Portfolio, rules: StrategyRules = RULES
) -> list[LifecycleAlert]:
    """Exits pre-empt everything else. Stops are only ever raised."""

    def alert(action: LifecycleAction, shares: int, reason: str, **extra) -> LifecycleAlert:
        return LifecycleAlert(
            position_id=p.id, ticker=p.ticker, action=action, price=round(price, 2),
            shares=shares, reason=reason, **extra,
        )

    sessions = sum(d > p.opened_on for d in s.dates)
    gain = price / p.avg_cost - 1
    since_open = [float(lo) for d, lo in zip(s.dates, s.low, strict=True) if d > p.stop_set_on]
    if price <= p.stop or (since_open and min(since_open) <= p.stop):
        exit_alert = alert(LifecycleAction.EXIT_STOP, p.shares, f"stop {p.stop:.2f} was touched")
        # The stop may have been hit intraday and the price recovered: the fill to expect is the stop.
        return [exit_alert.model_copy(update={"price": round(min(price, p.stop), 2)})]

    time_limit = rules.time_stop_days[p.playbook]
    if sessions >= time_limit and gain < rules.time_stop_max_gain_pct:
        return [alert(LifecycleAction.EXIT_TIME, p.shares,
                      f"{sessions} sessions with {gain:+.1%}: capital is stagnant")]

    window = rules.trailing_sma_days[p.playbook]
    average = sma(s.close, window)
    if gain > 0 and s.dates[-1] > p.opened_on and float(s.close[-1]) < average:
        return [alert(LifecycleAction.EXIT_TRAIL, p.shares,
                      f"closed below the {window}-day moving average ({average:.2f})")]

    alerts = []
    initial_risk = p.avg_cost - p.initial_stop
    r_multiple = (price - p.avg_cost) / initial_risk if initial_risk > 0 else 0.0
    if not p.trimmed and r_multiple >= rules.trim_at_r_multiple:
        shares = math.floor(p.shares * rules.trim_fraction)
        if shares >= 1:
            alerts.append(alert(
                LifecycleAction.TRIM, shares, f"position is at {r_multiple:.1f}R: lock in partial profit",
                new_stop=round(max(p.stop, p.avg_cost), 2),
            ))
    if alerts:
        return alerts  # never advise trimming and adding in the same breath
    try:
        shares, stop = plan_add_on(p, price, portfolio, rules)
        alerts.append(alert(LifecycleAction.ADD, shares, f"profit cushion of {gain:.1%} supports an add-on",
                            new_stop=stop, escalated=True))
    except RiskRejection:
        pass
    return alerts
