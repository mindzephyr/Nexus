"""The graph end to end: approval gate, restarts, expiry, kill switch, lifecycle."""

import json
from datetime import UTC, datetime, timedelta

import pytest

from nexus.agents.offline import OfflineTrio
from nexus.config import FIXTURE_AS_OF
from nexus.evaluation.suite import evaluate
from nexus.runtime import OperatorError
from nexus.safety.guards import KillSwitchEngaged


def sid(ticker):
    return f"{ticker}-{FIXTURE_AS_OF:%Y%m%d}"


def test_evaluation_suite_is_green(settings):
    report = evaluate(settings)
    assert [s for s in report["scenarios"] if not s["passed"]] == []
    assert [f for f in report["faults"] if not f["passed"]] == []


def test_negative_expectancy_never_reaches_the_trio(runtime):
    seen = []

    class Spy(OfflineTrio):
        def specialist(self, brief, tools):
            seen.append(brief.candidate.ticker)
            return super().specialist(brief, tools)

    rt = runtime(Spy())
    rt.scan()
    assert "JOLT" not in seen and "FLUX" in seen


def test_scan_is_idempotent_within_a_session(runtime):
    rt = runtime()
    assert rt.scan()["results"]
    sent = len(rt.notifier.sent)
    assert rt.scan()["results"] == [] and len(rt.notifier.sent) == sent


def test_stale_and_faulted_signals_can_be_rescanned(runtime):
    class Flaky(OfflineTrio):
        def specialist(self, brief, tools):
            if brief.candidate.ticker == "ARVN" and not healthy:
                raise RuntimeError("outage")
            return super().specialist(brief, tools)

    healthy = []
    rt = runtime(Flaky())
    rt.scan()
    override = rt.settings.var_dir / "quote_overrides.json"
    override.write_text(json.dumps({"FLUX": 53.0}))
    assert rt.decide(sid("FLUX"), True)["status"] == "stale"
    healthy.append(True)
    again = {r["id"]: r for r in rt.scan()["results"]}
    assert set(again) == {sid("FLUX") + "-R2", sid("ARVN") + "-R2"}
    assert again[sid("FLUX") + "-R2"]["plan"]["entry"] == 53.0 and again[sid("ARVN") + "-R2"]["verdict"] == "keep"
    assert rt.ledger.signal(sid("FLUX"))["status"] == "stale"
    assert rt.decide(sid("FLUX") + "-R2", True)["status"] == "approved"


def test_approval_survives_a_restart_and_places_no_order(runtime):
    runtime().scan()
    rt = runtime()
    assert rt.decide(sid("FLUX"), True)["status"] == "approved"
    assert rt.ledger.positions() == [], "approval alone never opens a position"
    assert rt.notifier.sent == [], "resuming does not send the briefing again"
    with pytest.raises(OperatorError):
        rt.decide(sid("FLUX"), True)


def test_shadow_mode_is_silent(runtime):
    rt = runtime(mode="shadow")
    rt.scan()
    assert rt.notifier.sent == [] and rt.pending() == []
    assert rt.ledger.signal(sid("FLUX"))["status"] == "shadow"


def test_escalated_approval_needs_a_reason(runtime):
    rt = runtime()
    rt.scan()
    with pytest.raises(OperatorError, match="reason"):
        rt.decide(sid("INJX"), True)
    assert rt.decide(sid("INJX"), True, "checked the contract filing myself")["status"] == "approved"
    assert "checked the contract" in rt.ledger.journal_entries()[-1]["reason"]


def test_expired_stale_and_blocked_approvals(runtime):
    rt = runtime()
    rt.scan()
    override = rt.settings.var_dir / "quote_overrides.json"
    override.write_text(json.dumps({"FLUX": 60.0}))
    assert rt.decide(sid("FLUX"), True)["status"] == "stale"
    override.write_text("{broken")
    assert rt.decide(sid("DRFT"), True)["status"] == "blocked"
    override.unlink()
    rt.kill_switch.engage("test")
    assert rt.decide(sid("GRVL"), True)["status"] == "blocked"
    rt.kill_switch.release()
    rt.deps.clock = lambda: datetime.now(UTC) + timedelta(hours=2)
    assert rt.decide(sid("ARVN"), True)["status"] == "expired"


def test_approved_plans_reserve_risk_budget(runtime):
    rt = runtime(starting_equity=25_000)  # sector caps allow $7.5k each, so a third full position breaks gross exposure
    rt.scan()
    for ticker in ("FLUX", "INJX", "BLDR", "DRFT"):  # two full, two halved
        assert rt.decide(sid(ticker), True, "fits within the account")["status"] == "approved"
    assert rt.decide(sid("ARVN"), True, "this should no longer fit")["status"] == "stale"


def test_kill_switch_stops_scans_and_monitoring(runtime):
    rt = runtime()
    rt.kill_switch.engage("drill")
    for action in (rt.scan, rt.monitor):
        with pytest.raises(KillSwitchEngaged):
            action()


def test_undelivered_briefing_does_not_wait_for_approval(runtime):
    rt = runtime()

    def fail(_text):
        raise ConnectionError("channel down")

    rt.notifier.send = fail
    rt.scan()
    assert rt.pending() == [] and rt.ledger.signal(sid("FLUX"))["status"] == "undelivered"


def test_fills_must_match_the_plan_or_be_journaled(runtime):
    rt = runtime()
    rt.scan()
    with pytest.raises(OperatorError, match="only approved"):
        rt.record_fill(sid("FLUX"), 51, 10)
    rt.decide(sid("FLUX"), True)
    plan = rt.ledger.signal(sid("FLUX"))["plan"]
    with pytest.raises(OperatorError, match="policy exception"):
        rt.record_fill(sid("FLUX"), plan["entry"], plan["shares"] + 1)
    p = rt.record_fill(sid("FLUX"), plan["entry"] - 0.5, plan["shares"])
    assert p.stop >= round(p.avg_cost * 0.95, 2) and p.stop >= plan["stop"]


def test_lifecycle_over_two_weeks(runtime, settings):
    """Advance market time by restarting on later dates, as a scheduled job would."""
    from dataclasses import replace

    from nexus.evaluation.suite import Silent
    from nexus.runtime import NexusRuntime

    def on(days):  # real stdio subprocesses, each with its own market date
        return NexusRuntime(replace(settings, as_of=FIXTURE_AS_OF + timedelta(days=days)), trio=OfflineTrio(), notifier=Silent())

    with on(0) as rt:
        rt.scan()
        for t in ("ARVN", "FLUX"):
            rt.decide(sid(t), True)
            plan = rt.ledger.signal(sid(t))["plan"]
            rt.record_fill(sid(t), plan["entry"], plan["shares"])
        assert rt.ledger.signal(sid("ARVN"))["ret_5d"] is None
    with on(7) as rt:
        alerts = {(a.ticker, a.action): i for i, a in rt.monitor()}
        review = alerts[("ARVN", "thesis_review")]
        assert rt.monitor() == [], "the same filing does not alert twice"
        with pytest.raises(OperatorError):
            rt.act(review, done=False)
        rt.act(review, done=False, reason="customer is under five percent of revenue")
        rt.backfill()
        assert rt.ledger.signal(sid("CYGN"))["ret_5d"] < 0, "vetoed signals get outcomes too"
        assert rt.precedents.losing_precedents("minervini", "VCP")
    with on(14) as rt:
        alert_id, add = next((i, a) for i, a in rt.monitor() if a.ticker == "FLUX")
        assert add.action == "add_on" and add.escalated
        with pytest.raises(OperatorError, match="anti-averaging"):
            rt.act(alert_id, done=True, price=40.0)
        before = rt.ledger.positions()[-1]
        after = rt.act(alert_id, done=True)
        assert after.shares > before.shares and after.stop > before.stop
