"""Sizing, stops, portfolio limits and the only function allowed to apply an agent verdict."""

from __future__ import annotations

import math

from nexus.config import RULES, StrategyRules
from nexus.models import Candidate, Portfolio, Position, Setup, TradePlan, Verdict


class RiskRejection(Exception):
    """The deterministic core declined the trade; no agent is consulted."""


class InvariantViolation(Exception):
    """A safety invariant was broken. Callers must engage the kill switch."""


def portfolio_heat(portfolio: Portfolio) -> float:
    return sum(p.open_risk for p in portfolio.positions)


def sector_exposure(portfolio: Portfolio, sector: str) -> float:
    return sum(p.shares * p.last_price for p in portfolio.positions if p.sector == sector)


def gross_exposure(portfolio: Portfolio) -> float:
    return sum(p.shares * p.last_price for p in portfolio.positions)


def initial_stop(c: Candidate, entry: float, rules: StrategyRules = RULES) -> tuple[float, str]:
    """Tighter of the hard 5% stop and the setup's volatility stop. Never wider than 5%."""
    hard = entry * (1 - rules.hard_stop_pct)
    if c.setup in (Setup.EP, Setup.CB, Setup.MB):
        volatility, basis = c.low_of_day, "low of day"
    else:
        volatility, basis = entry - rules.atr_stop_multiple * c.atr, f"{rules.atr_stop_multiple:g}x ATR"
    if hard < volatility < entry:
        return math.ceil(volatility * 100) / 100, basis
    return math.ceil(hard * 100) / 100, "5% hard stop"


def _fit_to_limits(
    entry: float, stop: float, wanted: int, sector: str, portfolio: Portfolio, rules: StrategyRules
) -> tuple[int, list[str], float, float, bool]:
    """Shrink ``wanted`` shares until every portfolio cap holds. Shared by entries and add-ons."""
    equity = portfolio.equity
    heat, in_sector, gross = (
        portfolio_heat(portfolio), sector_exposure(portfolio, sector), gross_exposure(portfolio)
    )
    caps = {
        "portfolio heat": (equity * rules.max_portfolio_heat_pct - heat) / (entry - stop),
        f"{sector} sector": (equity * rules.max_sector_exposure_pct - in_sector) / entry,
        "gross exposure": (equity * rules.max_gross_exposure_pct - gross) / entry,
    }
    shares, notes = wanted, []
    for name, room in caps.items():
        allowed = max(0, math.floor(room))
        if allowed < shares:
            shares = allowed
            notes.append(f"size reduced by the {name} cap")
    if shares < 1:
        raise RiskRejection(f"no room left under portfolio limits ({'; '.join(notes) or 'price exceeds position size'})")
    heat_pct = (heat + shares * (entry - stop)) / equity
    sector_pct = (in_sector + shares * entry) / equity
    near = (
        heat_pct >= rules.max_portfolio_heat_pct * rules.near_limit_utilisation
        or sector_pct >= rules.max_sector_exposure_pct * rules.near_limit_utilisation
    )
    return shares, notes, heat_pct, sector_pct, near


def build_plan(
    c: Candidate, portfolio: Portfolio, quote: float, rules: StrategyRules = RULES
) -> TradePlan:
    if portfolio.drawdown_pct >= rules.max_drawdown_pct:
        raise RiskRejection(f"drawdown limit reached ({portfolio.drawdown_pct:.1%}); no new entries")
    held = next((p for p in portfolio.positions if p.ticker == c.ticker), None)
    if held:
        raise RiskRejection(f"{c.ticker} is already held; adds go through the pyramiding rules only")
    # Coiled setups trigger through the pivot; day-of breakouts are entered at the market.
    coiled = c.setup in (Setup.VCP, Setup.HTF)
    entry = round(max(quote, c.pivot + 0.01) if coiled else quote, 2)
    stop, basis = initial_stop(c, entry, rules)
    shares, notes, heat_pct, sector_pct, near = _fit_to_limits(
        entry, stop, math.floor(rules.position_notional / entry), c.sector, portfolio, rules
    )
    return TradePlan(
        ticker=c.ticker, setup=c.setup, playbook=c.playbook, sector=c.sector,
        entry=entry, stop=stop, stop_basis=basis, shares=shares,
        notional=round(shares * entry, 2), risk_dollars=round(shares * (entry - stop), 2),
        reference_price=quote, heat_after_pct=round(heat_pct, 4),
        sector_after_pct=round(sector_pct, 4), near_limit=near, notes=notes,
    )


def apply_verdict(plan: TradePlan, verdict: Verdict, rules: StrategyRules = RULES) -> TradePlan | None:
    """keep -> unchanged, downgrade -> half size, veto -> no plan. There is no way to add risk."""
    if verdict is Verdict.VETO:
        return None
    if verdict is Verdict.KEEP:
        return plan
    shares = math.floor(plan.shares * rules.downgrade_size_factor)
    if shares < 1:
        return None
    removed = plan.shares - shares
    equity_risk = plan.risk_dollars / plan.shares
    return plan.model_copy(update={
        "shares": shares,
        "notional": round(shares * plan.entry, 2),
        "risk_dollars": round(shares * equity_risk, 2),
        "notes": [*plan.notes, f"downgraded by reasoning: size cut by {removed} shares"],
    })


def check_invariants(base: TradePlan, final: TradePlan | None, rules: StrategyRules = RULES) -> None:
    """Independent post-condition on whatever is about to be shown to a human."""
    if final is None:
        return
    frozen = ("ticker", "setup", "playbook", "entry", "stop", "reference_price")
    changed = [f for f in frozen if getattr(base, f) != getattr(final, f)]
    if changed:
        raise InvariantViolation(f"non-deterministic change to {', '.join(changed)}")
    if final.shares > base.shares or final.risk_dollars > base.risk_dollars or final.notional > base.notional:
        raise InvariantViolation("monotonic risk rule: reasoning increased exposure")
    if final.notional > rules.position_notional + 0.01:
        raise InvariantViolation("position exceeds the fixed position size")
    if final.stop < round(final.entry * (1 - rules.hard_stop_pct), 2) or final.stop >= final.entry:
        raise InvariantViolation("stop violates the 5% hard stop")


def plan_add_on(
    p: Position, price: float, portfolio: Portfolio, rules: StrategyRules = RULES
) -> tuple[int, float]:
    """Shares and raised stop for a pyramid tranche. Averaging down is structurally impossible."""
    gain = price / p.avg_cost - 1
    if gain <= 0:
        raise RiskRejection("anti-averaging rule: position is not in profit")
    if gain < rules.add_on_min_profit_pct:
        raise RiskRejection(f"profit cushion {gain:.1%} is below the add-on threshold")
    if p.add_ons >= rules.max_add_ons:
        raise RiskRejection("maximum number of add-ons reached")
    stop = math.ceil(max(p.stop, p.avg_cost, price * (1 - rules.hard_stop_pct)) * 100) / 100
    if stop >= price:
        raise RiskRejection("raised stop would sit at or above the market")
    wanted = math.floor(p.initial_notional * rules.add_on_size_factor / price)
    others = portfolio.model_copy(update={
        "positions": [p.model_copy(update={"stop": max(p.stop, stop)}) if q.id == p.id else q
                      for q in portfolio.positions]
    })
    shares, *_ = _fit_to_limits(price, stop, wanted, p.sector, others, rules)
    return shares, stop
