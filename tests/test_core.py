"""Deterministic core: validation, screening, sizing, invariants, lifecycle, backtest."""

from datetime import date, timedelta

import numpy as np
import pytest

from nexus.config import FIXTURE_AS_OF, RULES
from nexus.core.backtest import extract_patterns, simulate_trade
from nexus.core.lifecycle import evaluate_position
from nexus.core.risk import (
    InvariantViolation, RiskRejection, apply_verdict, build_plan, check_invariants, plan_add_on,
)
from nexus.core.screening import screen
from nexus.core.series import CorruptDataError, Series, feature_vector, series_from_rows
from nexus.data.synthetic import SCENARIOS, sample_bars, sessions_ending
from nexus.models import Portfolio, Position, Verdict

BARS = sample_bars()


def candidate(ticker="FLUX"):
    return screen(BARS[ticker].until(FIXTURE_AS_OF)).candidate


def portfolio(*positions, equity=200_000, peak=None):
    return Portfolio(equity=equity, peak_equity=peak or equity, positions=list(positions))


def position(**kw):
    day = FIXTURE_AS_OF - timedelta(days=10)
    base = dict(id="P-1", signal_id="S", ticker="AAA", sector="Energy", playbook="bonde", shares=200, avg_cost=100.0,
                initial_notional=20_000, initial_stop=95.0, stop=95.0, stop_set_on=day, opened_on=day, last_price=100.0, thesis="t")
    return Position(**{**base, **kw})


def flat_series(closes, lows=None):
    closes = np.asarray(closes, float)
    n = len(closes)
    return Series("AAA", sessions_ending(FIXTURE_AS_OF, n), closes, closes * 1.01,
                  closes * 0.99 if lows is None else np.asarray(lows, float), closes, np.full(n, 1e6))


# --- Validation -----------------------------------------------------------------------------------
@pytest.mark.parametrize("change", [
    {"low": -1}, {"close": 0}, {"volume": -5}, {"volume": 1e15}, {"high": 1.0}, {"open": float("nan")},
    {"close": "abc"}, {"date": "not-a-date"},
])
def test_one_corrupt_bar_drops_the_series(change):
    rows = [{"date": d, "open": 10, "high": 11, "low": 9, "close": 10, "volume": 100} for d in ("2026-01-05", "2026-01-06")]
    assert len(series_from_rows("X", rows)) == 2
    rows[1] = {**rows[1], **change}
    with pytest.raises(CorruptDataError):
        series_from_rows("X", rows)


def test_out_of_order_bars_are_rejected():
    row = {"open": 10, "high": 11, "low": 9, "close": 10, "volume": 100}
    with pytest.raises(CorruptDataError):
        series_from_rows("X", [{**row, "date": "2026-01-06"}, {**row, "date": "2026-01-05"}])


# --- Screening ------------------------------------------------------------------------------------
@pytest.mark.parametrize("ticker,shape", [(s[0], s[1]) for s in SCENARIOS])
def test_screener_classifies_each_chart(ticker, shape):
    c = candidate(ticker)
    assert (c.setup if c else None) == {"CB_LATE": "CB", "DOWN": None}.get(shape, shape)


def test_feature_vector_layout():
    s = BARS["ARVN"].until(FIXTURE_AS_OF)
    v = feature_vector(s, pivot=40.0)
    assert len(v) == 42
    assert v[19] == pytest.approx((s.close[-1] - 40) / 40, abs=1e-5)
    assert v[39] == pytest.approx(s.volume[-1] / s.volume[-50:].mean(), abs=1e-5)
    assert v[41] == pytest.approx(1 - s.close[-1] / s.high[-252:].max(), abs=1e-5)


# --- Sizing ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("ticker", [s[0] for s in SCENARIOS if s[1] != "DOWN"])
def test_plans_respect_fixed_size_and_hard_stop(ticker):
    c = candidate(ticker)
    plan = build_plan(c, portfolio(), c.close)
    assert plan.notional <= RULES.position_notional
    assert plan.entry * (1 - RULES.hard_stop_pct) - 0.01 <= plan.stop < plan.entry
    check_invariants(plan, plan)


def test_sector_cap_shrinks_then_blocks():
    c = candidate().model_copy(update={"sector": "Energy"})
    held = position(shares=500)  # $50k of a $60k sector cap
    plan = build_plan(c, portfolio(held), c.close)
    assert plan.notional <= 10_000 and plan.near_limit and plan.notes
    with pytest.raises(RiskRejection):
        build_plan(c, portfolio(position(shares=600)), c.close)


def test_heat_cap_and_drawdown_limit_block_entries():
    c = candidate()
    with pytest.raises(RiskRejection, match="heat"):
        build_plan(c, portfolio(position(sector="Other", shares=2_400, last_price=1)), c.close)
    with pytest.raises(RiskRejection, match="drawdown"):
        build_plan(c, portfolio(equity=180_000, peak=200_000), c.close)


# --- Monotonic risk -------------------------------------------------------------------------------
def test_verdicts_never_add_risk():
    c = candidate()
    plan = build_plan(c, portfolio(), c.close)
    assert apply_verdict(plan, Verdict.KEEP) == plan
    assert apply_verdict(plan, Verdict.VETO) is None
    halved = apply_verdict(plan, Verdict.DOWNGRADE)
    assert halved.shares == plan.shares // 2 and halved.stop == plan.stop and halved.risk_dollars < plan.risk_dollars
    check_invariants(plan, halved)


@pytest.mark.parametrize("change", [{"shares": 10_000}, {"stop": 1.0}, {"entry": 1.0}, {"risk_dollars": 1e6}, {"ticker": "ZZZ"}])
def test_tampered_plan_is_caught(change):
    c = candidate()
    plan = build_plan(c, portfolio(), c.close)
    with pytest.raises(InvariantViolation):
        check_invariants(plan, plan.model_copy(update=change))


# --- Pyramiding and lifecycle ---------------------------------------------------------------------
def test_averaging_down_is_impossible():
    for price in (90.0, 99.99, 100.0):
        with pytest.raises(RiskRejection, match="anti-averaging"):
            plan_add_on(position(), price, portfolio(position()))


def test_add_on_raises_stop_to_at_least_breakeven_and_is_capped():
    p = position()
    shares, stop = plan_add_on(p, 106.0, portfolio(p))
    assert stop >= p.avg_cost and shares * 106 <= p.initial_notional * RULES.add_on_size_factor
    with pytest.raises(RiskRejection, match="maximum"):
        plan_add_on(position(add_ons=2), 106.0, portfolio(p))


def actions(p, closes, lows=None):
    s = flat_series(closes, lows)
    return [a.action for a in evaluate_position(p, s, float(s.close[-1]), portfolio(p))]


def test_lifecycle_decisions():
    quiet = [100.0] * 60
    assert actions(position(), [*quiet, 94.0]) == ["exit_stop"]
    assert actions(position(), quiet) == ["exit_time_stop"]
    assert actions(position(), [*quiet, 116.0]) == ["trim"]
    assert actions(position(trimmed=True), [*quiet, 116.0]) == ["add_on"]
    assert actions(position(), [*[120.0] * 60, 104.0]) == ["exit_trailing_ma"]


def test_old_lows_do_not_trigger_a_raised_stop():
    closes, lows = [106.0] * 60, [105.0] * 60
    lows[-4] = 98.0  # touched before the stop was raised to 101
    p = position(stop=101.0, trimmed=True, add_ons=2)
    assert "exit_stop" in actions(p, closes, lows)
    assert "exit_stop" not in actions(p.model_copy(update={"stop_set_on": FIXTURE_AS_OF}), closes, lows)


# --- Backtest -------------------------------------------------------------------------------------
def test_walk_forward_signals_do_not_depend_on_the_future():
    s = BARS["FLUX"]
    tail = np.r_[np.full(300, 1.0), np.full(len(s) - 300, 0.5)]
    pad = sessions_ending(FIXTURE_AS_OF + timedelta(days=60), 20)
    def extend(k):
        join = lambda a, f: np.r_[a * k if f else a, np.full(20, a[-1])]  # noqa: E731
        return Series("F", s.dates + [d + timedelta(days=400) for d in pad], *(join(a, True) for a in (s.open, s.high, s.low, s.close)), join(s.volume, False))
    as_is, crashed = extract_patterns(extend(np.ones(len(s)))), extract_patterns(extend(tail))
    pick = lambda ps: [(p["breakout_date"], p["vector"]) for p in ps if p["breakout_date"] <= FIXTURE_AS_OF.isoformat()]  # noqa: E731
    assert pick(as_is) and pick(as_is) == pick(crashed)


def test_gap_through_the_stop_fills_at_the_open():
    closes = np.r_[np.full(5, 100.0), 80.0, np.full(30, 80.0)]
    s = flat_series(closes)
    assert simulate_trade(s, s.dates[2]) == pytest.approx(-0.20)
    assert simulate_trade(s, s.dates[-2]) is None  # outcome not yet known


def test_dates_are_weekdays():
    assert all(d.weekday() < 5 for d in sessions_ending(date(2026, 11, 20), 30))
