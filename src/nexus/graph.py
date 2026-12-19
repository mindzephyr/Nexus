"""The LangGraph workflow for one candidate.

    scanner -> backtest -> risk -> ground -> specialist -> challenger -> (rebuttal) -> arbitrator
            -> audit -> ledger -> notifier -> human_gate

Any node can end the run early with ``veto_reason``; every path, including every exception, goes
through the ledger. State is plain JSON so checkpoints survive restarts and upgrades.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any, TypedDict

from langgraph.errors import GraphBubbleUp
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from nexus.agents.evidence import EvidencePacket, EvidenceTools, Quote
from nexus.agents.trio import Brief, Budget, Trio
from nexus.config import RULES, Settings
from nexus.core.risk import InvariantViolation, RiskRejection, apply_verdict, build_plan, check_invariants
from nexus.core.screening import screen
from nexus.core.series import CorruptDataError, Series, series_from_rows
from nexus.evaluation.metrics import brier_score
from nexus.mcp_client import ScopedTools
from nexus.memory.ledger import Ledger
from nexus.models import (
    Candidate, Critique, EdgeReport, EvidenceItem, FinalVerdict, Portfolio, Playbook, Rebuttal, SpecialistDraft,
    TradePlan, Verdict,
)
from nexus.notify import Notifier, entry_briefing
from nexus.safety.escalation import EscalationContext, escalation_reasons, tuned_min_confidence
from nexus.safety.guards import KillSwitch, invalid_citations, validate_verdict_citations
from nexus.stores.precedents import PrecedentStore

log = logging.getLogger("nexus.graph")


class SignalState(TypedDict, total=False):
    signal_id: str
    ticker: str
    meta: dict[str, Any]
    started: float
    candidate: dict[str, Any]
    edge: dict[str, Any]
    base_plan: dict[str, Any]
    plan: dict[str, Any] | None
    evidence: list[dict[str, Any]]
    scratchpad: list[dict[str, Any]]
    precedents: list[dict[str, Any]]
    event_risks: list[str]
    calendar_available: bool
    dropped: int
    tokens: int
    llm_invoked: bool
    draft: dict[str, Any]
    critique: dict[str, Any]
    rebuttal: dict[str, Any]
    final: dict[str, Any]
    audit_passed: bool
    audit_failures: list[str]
    unverified: int
    escalations: list[str]
    veto_reason: str
    veto_stage: str
    fallback: str
    expires_at: str
    status: str
    status_detail: str


@dataclass
class Deps:
    settings: Settings
    scanner: ScopedTools
    backtest: ScopedTools
    research: ScopedTools
    approval: ScopedTools
    trio: Trio
    precedents: PrecedentStore
    ledger: Ledger
    notifier: Notifier
    kill_switch: KillSwitch
    portfolio: Callable[[], Portfolio]
    clock: Callable[[], datetime] = lambda: datetime.now(UTC)
    on_stage: Callable[[str], None] = lambda _stage: None  # progress display only


def fetch_series(tools: ScopedTools, ticker: str, market_date: date) -> Series:
    """Bars as served by MCP, re-validated on the host. Corrupt or stale series are rejected."""
    payload = tools.call("get_ohlcv", ticker=ticker)
    if payload.get("ticker") != ticker:
        raise CorruptDataError(f"asked for {ticker}, got {payload.get('ticker')}")
    s = series_from_rows(ticker, payload.get("bars") or [])
    if s.dates[-1] > market_date or (market_date - s.dates[-1]).days > RULES.max_bar_age_days:
        raise CorruptDataError(f"{ticker}: last bar {s.dates[-1]} does not fit market date {market_date}")
    return s


class Nodes:
    def __init__(self, deps: Deps) -> None:
        self.d = deps

    # --- Deterministic spine ---------------------------------------------------------------------
    def scanner(self, st: SignalState) -> dict[str, Any]:
        """Never trusts the server's classification: fetch, validate and re-screen on the host."""
        self.d.kill_switch.check()
        s = fetch_series(self.d.scanner, st["ticker"], self.d.settings.market_date())
        result = screen(s)
        if result.candidate is None:
            return {"veto_reason": result.reason, "veto_stage": "scanner"}
        meta = st["meta"]
        candidate = result.candidate.model_copy(update={
            "sector": meta["sector"], "peers": meta["peers"], "market_cap": meta["market_cap"]})
        return {"candidate": candidate.model_dump(mode="json")}

    def backtest(self, st: SignalState) -> dict[str, Any]:
        c = Candidate.model_validate(st["candidate"])
        as_of = c.market_date.isoformat()
        analogs = self.d.backtest.call("find_analogs", vector=c.features, setup_type=str(c.setup), as_of=as_of)
        result = self.d.backtest.call("run_backtest", ticker=c.ticker, strategy=str(c.setup), as_of=as_of)
        edge = EdgeReport(
            setup=c.setup, analog_count=analogs["count"], analog_win_rate=analogs["win_rate"],
            analog_expectancy_5d=analogs["expectancy_5d"], recent_expectancy_5d=analogs["recent_expectancy_5d"],
            nearest_distance=analogs["nearest_distance"], backtest_trades=result["trades"],
            backtest_win_rate=result["win_rate"], backtest_payoff_ratio=result["payoff_ratio"],
            backtest_expectancy_r=result["expectancy_r"],
        )
        out: dict[str, Any] = {"edge": edge.model_dump(mode="json")}
        # A thin sample is escalated to the human later; a negative one ends the run here.
        if edge.analog_count and edge.analog_expectancy_5d < 0:
            out |= {"veto_stage": "backtest", "veto_reason":
                    f"negative 5-day expectancy across {edge.analog_count} analogs ({edge.analog_expectancy_5d:+.2%})"}
        elif edge.backtest_trades >= RULES.min_backtest_trades and edge.backtest_expectancy_r < 0:
            out |= {"veto_stage": "backtest", "veto_reason": f"negative backtest expectancy ({edge.backtest_expectancy_r:+.2f}R)"}
        return out

    def risk(self, st: SignalState) -> dict[str, Any]:
        c = Candidate.model_validate(st["candidate"])
        quote = Quote.model_validate(self.d.scanner.call("get_quote", ticker=c.ticker))
        try:
            plan = build_plan(c, self.d.portfolio(), quote.price)
        except RiskRejection as exc:
            return {"veto_reason": str(exc), "veto_stage": "risk"}
        return {"base_plan": plan.model_dump(mode="json")}

    def ground(self, st: SignalState) -> dict[str, Any]:
        """Pre-generation grounding. Store 2 was queried (and can veto) in ``backtest``; here come
        Store 1 filings, the event calendar, then Store 3 losing precedents."""
        c, edge = Candidate.model_validate(st["candidate"]), EdgeReport.model_validate(st["edge"])
        packet = EvidencePacket()
        cap = f" Market capitalisation is about ${c.market_cap / 1e6:,.0f} million." if c.market_cap else ""
        packet.add("deterministic_core", c.ticker, (
            f"{c.ticker} shows a {c.setup} setup. The session gap was {c.gap_percent}% on {c.rvol} times average volume. "
            f"Average daily range is {c.adr_percent}%. The close is {c.pct_below_52w_high}% below the 52-week high.{cap}"))
        packet.add("pattern_memory", c.ticker, (
            f"The {edge.analog_count} closest historical charts had a 5-day win rate of {edge.analog_win_rate:.0%}. "
            f"The simulated strategy had a win rate of {edge.backtest_win_rate:.0%} and a payoff ratio of "
            f"{edge.backtest_payoff_ratio} over {edge.backtest_trades} trades."))
        tools = EvidenceTools(self.d.research, packet, c, self.d.settings.market_now())
        # Always searched by code: a model may skip this step and still claim that there was no news.
        tools.run("search_news", {"ticker": c.ticker}, "pre-generation grounding")
        if c.playbook is Playbook.QULLAMAGGIE and not tools.found_news:
            for peer in c.peers:  # no catalyst of its own: is this a sympathy move?
                tools.run("search_news", {"ticker": peer}, "pre-generation grounding: no company news, checking peers")
        tools.run("get_filing", {"ticker": c.ticker, "query": f"{c.setup} revenue offering risk guidance"}, "pre-generation grounding")
        window = RULES.holding_window_days[c.playbook]
        # Sessions to calendar days, rounded up over weekends.
        events = tools.run("get_earnings_calendar", {"ticker": c.ticker, "horizon_days": window * 7 // 5 + 1}, "pre-generation grounding")
        precedents = self.d.precedents.losing_precedents(c.playbook, f"{c.setup} {c.sector}")
        return {
            "evidence": _dump(packet.items), "scratchpad": tools.trace, "precedents": precedents, "dropped": tools.dropped,
            "calendar_available": "No event calendar" not in events[0].text,
            "event_risks": [e.text for e in events if not e.text.startswith("No ")],
        }

    # --- Agent trio ------------------------------------------------------------------------------
    def _brief(self, st: SignalState) -> Brief:
        return Brief(
            candidate=Candidate.model_validate(st["candidate"]),
            packet=EvidencePacket(_evidence(st)),
            budget=Budget(deadline=st["started"] + self.d.settings.latency_budget(), tokens_used=st.get("tokens", 0)),
            precedents=st.get("precedents", []),
        )

    def specialist(self, st: SignalState) -> dict[str, Any]:
        brief = self._brief(st)
        tools = EvidenceTools(self.d.research, brief.packet, brief.candidate, self.d.settings.market_now())
        draft = self.d.trio.specialist(brief, tools)
        return {
            "draft": draft.model_dump(mode="json"), "evidence": _dump(brief.packet.items),
            "scratchpad": [*st["scratchpad"], *tools.trace], "dropped": st["dropped"] + tools.dropped,
            "tokens": brief.budget.tokens_used,
        }

    def challenger(self, st: SignalState) -> dict[str, Any]:
        brief = self._brief(st)
        critique = self.d.trio.challenger(brief, SpecialistDraft.model_validate(st["draft"]))
        return {"critique": critique.model_dump(mode="json"), "tokens": brief.budget.tokens_used}

    def rebuttal(self, st: SignalState) -> dict[str, Any]:
        brief = self._brief(st)
        rebuttal = self.d.trio.rebuttal(
            brief, SpecialistDraft.model_validate(st["draft"]), Critique.model_validate(st["critique"]))
        return {"rebuttal": rebuttal.model_dump(mode="json"), "tokens": brief.budget.tokens_used}

    def arbitrator(self, st: SignalState) -> dict[str, Any]:
        brief = self._brief(st)
        final = self.d.trio.arbitrator(
            brief, SpecialistDraft.model_validate(st["draft"]), Critique.model_validate(st["critique"]), _rebuttal(st))
        return {"final": final.model_dump(mode="json"), "tokens": brief.budget.tokens_used}

    # --- Gates -----------------------------------------------------------------------------------
    def audit(self, st: SignalState) -> dict[str, Any]:
        evidence, final = _evidence(st), FinalVerdict.model_validate(st["final"])
        draft, critique, rebuttal = SpecialistDraft.model_validate(st["draft"]), Critique.model_validate(st["critique"]), _rebuttal(st)
        result = validate_verdict_citations(final.rationale, final.citations, evidence)
        earlier = [*draft.citations, *(o.citation for o in critique.objections), *(rebuttal.citations if rebuttal else [])]
        out: dict[str, Any] = {
            "audit_passed": result.passed, "audit_failures": result.failures,
            "unverified": len(result.failures) + len(invalid_citations(earlier, evidence)),
        }
        if not result.passed:
            return out | {"veto_stage": "citation_audit", "veto_reason": f"citation audit failed: {result.failures[0]}"}

        base = TradePlan.model_validate(st["base_plan"])
        plan = apply_verdict(base, final.verdict)
        check_invariants(base, plan)
        if plan is None:
            return out | {"veto_stage": "arbitrator", "veto_reason": final.rationale}
        outcomes = self.d.ledger.signals("ret_5d IS NOT NULL AND confidence IS NOT NULL")
        failures = self.d.ledger.recent_audit_failures()
        reasons = escalation_reasons(EscalationContext(
            plan=plan, edge=EdgeReport.model_validate(st["edge"]), verdict=final, critique=critique, rebuttal=rebuttal,
            specialist_verdict=draft.verdict, evidence=evidence, event_risks=st["event_risks"],
            calendar_available=st["calendar_available"], dropped_records=st["dropped"], recent_audit_failures=failures,
            min_confidence=tuned_min_confidence(brier_score(outcomes), len(outcomes)),
        ))
        return out | {"plan": plan.model_dump(mode="json"), "escalations": reasons}

    def ledger(self, st: SignalState) -> dict[str, Any]:
        vetoed = "veto_reason" in st
        final, candidate = st.get("final"), st.get("candidate")
        verdict = Verdict.VETO if vetoed else Verdict(final["verdict"])
        reasoning = st.get("veto_reason") or final["rationale"]
        # An audit veto is the code's decision, so the rejected answer's confidence is not scored.
        confidence = final["confidence"] if final and st.get("audit_passed") else None
        market_date = candidate["market_date"] if candidate else self.d.settings.market_date().isoformat()
        status = "vetoed" if vetoed else "shadow" if self.d.settings.mode == "shadow" else "awaiting_approval"
        self.d.ledger.record_signal({
            "id": st["signal_id"], "created_at": datetime.now(UTC).isoformat(), "market_date": market_date,
            "ticker": st["ticker"], "setup": candidate and candidate["setup"], "playbook": candidate and candidate["playbook"],
            "verdict": str(verdict), "confidence": confidence, "stage": st.get("veto_stage", "arbitrator"), "status": status,
            "price": candidate and candidate["close"], "llm_invoked": int("draft" in st),
            "audit_passed": None if "audit_passed" not in st else int(st["audit_passed"]),
            "unverified_claims": st.get("unverified", 0), "fallback": st.get("fallback"),
            "specialist_verdict": st["draft"]["verdict"] if "draft" in st else None,
            "challenger_verdict": st["critique"]["proposed_verdict"] if "critique" in st else None,
            "escalations": st.get("escalations", []), "latency_s": round(time.time() - st["started"], 3),
            "plan": st.get("plan"),
            "trace": {"reasoner": self.d.trio.name, "reasoning": reasoning, **{k: st.get(k) for k in (
                "candidate", "edge", "base_plan", "evidence", "scratchpad", "precedents", "draft", "critique",
                "rebuttal", "final", "audit_failures", "tokens")}},
        })
        if candidate:
            self.d.precedents.record(
                st["signal_id"], playbook=candidate["playbook"], setup=candidate["setup"], ticker=st["ticker"],
                verdict=verdict, reasoning=reasoning, decided_on=market_date)
        return {"status": status}

    def notifier(self, st: SignalState) -> dict[str, Any]:
        self.d.kill_switch.check()
        plan = TradePlan.model_validate(st["plan"])
        expires = self.d.clock() + timedelta(minutes=RULES.alert_ttl_minutes[plan.playbook])
        self.d.notifier.send(entry_briefing(
            st["signal_id"], plan, FinalVerdict.model_validate(st["final"]), EdgeReport.model_validate(st["edge"]),
            st["escalations"], expires))
        return {"expires_at": expires.isoformat()}

    def human_gate(self, st: SignalState) -> dict[str, Any]:
        """Pause until a person decides. Approval only unlocks manual execution: no order is sent."""
        answer = interrupt({"signal_id": st["signal_id"], "plan": st["plan"], "escalations": st["escalations"],
                            "expires_at": st["expires_at"]})
        status, detail = self._decide(st, answer)
        self.d.ledger.set_status(st["signal_id"], status)
        self.d.ledger.journal(
            market_date=self.d.settings.market_date(), subject=st["signal_id"], ticker=st["ticker"], action="entry",
            decision=status, price=st["plan"]["entry"], shares=st["plan"]["shares"],
            reason="; ".join(x for x in (answer.get("reason"), detail) if x) or "no reason given")
        return {"status": status, "status_detail": detail}

    def _decide(self, st: SignalState, answer: dict[str, Any]) -> tuple[str, str]:
        if answer.get("decision") != "approve":
            return "rejected", "rejected by the operator"
        if self.d.kill_switch.engaged:
            return "blocked", "kill switch is engaged"
        if self.d.clock() > datetime.fromisoformat(st["expires_at"]):
            return "expired", "the approval window has closed"
        plan = TradePlan.model_validate(st["plan"])
        try:
            quote = Quote.model_validate(self.d.approval.call("get_quote", ticker=plan.ticker)).price
            drift = quote / plan.reference_price - 1
            if abs(drift) > RULES.max_quote_drift_pct or quote <= plan.stop:
                return "stale", f"price moved {drift:+.1%} since the plan was built; rescan to recalculate"
            current = build_plan(Candidate.model_validate(st["candidate"]), self.d.portfolio(), plan.reference_price)
            if current.shares < plan.shares:
                return "stale", "portfolio limits no longer allow this size; rescan to recalculate"
        except RiskRejection as exc:
            return "stale", f"portfolio limits changed: {exc}"
        except Exception as exc:  # fail safe: an unverifiable approval is not an approval
            log.exception("approval checks failed for %s", st["signal_id"])
            return "blocked", f"approval checks failed ({type(exc).__name__})"
        return "approved", "place the order manually, then record the fill"


def _dump(items: list[EvidenceItem]) -> list[dict[str, Any]]:
    return [i.model_dump(mode="json") for i in items]


def _evidence(st: SignalState) -> list[EvidenceItem]:
    return [EvidenceItem.model_validate(e) for e in st["evidence"]]


def _rebuttal(st: SignalState) -> Rebuttal | None:
    return Rebuttal.model_validate(st["rebuttal"]) if st.get("rebuttal") else None


def build_graph(deps: Deps, checkpointer: Any) -> Any:
    nodes = Nodes(deps)

    def fail_safe(stage: str, fn: Callable[[SignalState], dict[str, Any]]) -> Callable[[SignalState], dict[str, Any]]:
        """Every unhandled fault becomes a deterministic veto. A broken invariant also halts Nexus."""

        def run(st: SignalState) -> dict[str, Any]:
            try:
                deps.on_stage(stage)
                return fn(st)
            except GraphBubbleUp:
                raise
            except InvariantViolation as exc:
                deps.kill_switch.engage(f"safety invariant violated on {st['signal_id']}: {exc}")
                error = f"safety invariant violated: {exc}"
            except Exception as exc:
                log.warning("%s failed for %s", stage, st["signal_id"], exc_info=True)
                error = f"{type(exc).__name__}: {exc}"
            return {"veto_stage": stage, "veto_reason": f"fail-safe veto in {stage}: {error}", "fallback": error}

        return run

    g = StateGraph(SignalState)
    for name in ("scanner", "backtest", "risk", "ground", "specialist", "challenger", "rebuttal", "arbitrator", "audit", "ledger", "notifier"):
        g.add_node(name, fail_safe(name, getattr(nodes, name)))
    g.add_node("human_gate", nodes.human_gate)

    def unless_vetoed(following: str) -> Callable[[SignalState], str]:
        return lambda st: "ledger" if "veto_reason" in st else following

    g.add_edge(START, "scanner")
    for here, following in (("scanner", "backtest"), ("backtest", "risk"), ("risk", "ground"), ("ground", "specialist"),
                            ("specialist", "challenger"), ("rebuttal", "arbitrator"), ("arbitrator", "audit")):
        g.add_conditional_edges(here, unless_vetoed(following), ["ledger", following])

    def after_challenger(st: SignalState) -> str:
        if "veto_reason" in st:
            return "ledger"
        contested = st["critique"]["objections"] or st["critique"]["proposed_verdict"] != st["draft"]["verdict"]
        return "rebuttal" if contested and RULES.max_rebuttal_rounds else "arbitrator"

    g.add_conditional_edges("challenger", after_challenger, ["ledger", "rebuttal", "arbitrator"])
    g.add_edge("audit", "ledger")
    g.add_conditional_edges("ledger", lambda st: "notifier" if st.get("status") == "awaiting_approval" and "veto_reason" not in st else END,
                            ["notifier", END])
    # If dispatch failed, the fail-safe wrapper set veto_reason: nobody was told, so nothing waits.
    g.add_conditional_edges("notifier", lambda st: "undelivered" if "veto_reason" in st else "human_gate", ["undelivered", "human_gate"])

    def undelivered(st: SignalState) -> dict[str, Any]:
        deps.ledger.set_status(st["signal_id"], "undelivered")
        return {"status": "undelivered"}

    g.add_node("undelivered", undelivered)
    g.add_edge("undelivered", END)
    g.add_edge("human_gate", END)
    return g.compile(checkpointer=checkpointer)
