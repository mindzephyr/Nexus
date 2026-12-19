"""Human-intervention triggers (Safety Plan section 4): routine briefing or escalated review."""

from __future__ import annotations

from dataclasses import dataclass

from nexus.config import RULES, StrategyRules
from nexus.models import Critique, EdgeReport, EvidenceItem, FinalVerdict, Rebuttal, TradePlan, Verdict


@dataclass(frozen=True)
class EscalationContext:
    plan: TradePlan
    edge: EdgeReport
    verdict: FinalVerdict
    critique: Critique
    rebuttal: Rebuttal | None
    specialist_verdict: Verdict
    evidence: list[EvidenceItem]
    event_risks: list[str]
    calendar_available: bool
    dropped_records: int
    recent_audit_failures: int
    min_confidence: float


def tuned_min_confidence(brier: float | None, outcomes: int, rules: StrategyRules = RULES) -> float:
    """Feedback loop: when realised calibration is poor, demand more confidence before a briefing
    counts as routine. It can only tighten."""
    if brier is not None and outcomes >= rules.min_outcomes_for_tuning and brier > rules.brier_alarm:
        return rules.strict_min_confidence
    return rules.min_confidence


def escalation_reasons(c: EscalationContext, rules: StrategyRules = RULES) -> list[str]:
    reasons = []
    unresolved = (
        c.rebuttal is not None and not c.rebuttal.concedes and c.critique.proposed_verdict != c.specialist_verdict
    )
    if unresolved:
        reasons.append("ambiguity: Specialist and Challenger still disagree after the rebuttal")
    if c.verdict.verdict is Verdict.DOWNGRADE and c.verdict.conflicting_evidence:
        reasons.append("ambiguity: downgrade with conflicting evidence")
    if c.verdict.confidence < c.min_confidence:
        reasons.append(f"low confidence: {c.verdict.confidence:.2f} is below {c.min_confidence:.2f}")
    if c.edge.analog_count < rules.min_analogs:
        reasons.append(f"novelty: only {c.edge.analog_count} historical analogs")
    elif (c.edge.nearest_distance or 0) > rules.max_analog_distance:
        reasons.append(f"novelty: closest analog is distant ({c.edge.nearest_distance:.2f})")
    if c.edge.backtest_trades < rules.min_backtest_trades:
        reasons.append(f"thin backtest: {c.edge.backtest_trades} trades")
    if c.edge.recent_expectancy_5d is not None and c.edge.recent_expectancy_5d < 0:
        reasons.append("regime shift: the most recent analogs lost money")
    if c.plan.near_limit:
        reasons.append("high impact: trade pushes portfolio heat or sector exposure near its cap")
    reasons += [f"event risk: {e}" for e in c.event_risks]
    if not c.calendar_available:
        reasons.append("event risk: no event calendar available, check earnings and event dates manually")
    flagged = [e.id for e in c.evidence if e.injection_flags]
    if flagged:
        reasons.append(f"data integrity: suspected prompt injection in {', '.join(flagged)}")
    if c.dropped_records:
        reasons.append(f"data integrity: {c.dropped_records} malformed or stale records were dropped")
    if c.recent_audit_failures >= rules.repeated_audit_failures:
        reasons.append(f"system integrity: {c.recent_audit_failures} recent citation audit failures")
    return reasons
