"""Contract between the graph and whichever reasoner is configured, plus budgets and rubrics."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Protocol

from nexus.agents.evidence import EvidencePacket, EvidenceTools
from nexus.config import RULES
from nexus.models import Candidate, Critique, FinalVerdict, Playbook, Rebuttal, SpecialistDraft


class AgentError(RuntimeError):
    """An agent failed to produce a usable answer. The pipeline turns this into a veto."""


class BudgetExceeded(AgentError):
    pass


@dataclass
class Budget:
    """Per-candidate circuit breaker for tokens and wall-clock time."""

    deadline: float
    tokens_used: int = 0
    token_limit: int = RULES.token_budget

    def remaining_seconds(self) -> float:
        left = self.deadline - time.time()
        if left <= 0:
            raise BudgetExceeded("latency budget exhausted")
        if self.tokens_used >= self.token_limit:
            raise BudgetExceeded(f"token budget exhausted ({self.tokens_used})")
        return left


@dataclass
class Brief:
    """Everything the agents may know. Entry, stop and share count are withheld on purpose."""

    candidate: Candidate
    packet: EvidencePacket
    budget: Budget
    precedents: list[dict[str, Any]] = field(default_factory=list)


class Trio(Protocol):
    name: str

    def specialist(self, brief: Brief, tools: EvidenceTools) -> SpecialistDraft: ...
    def challenger(self, brief: Brief, draft: SpecialistDraft) -> Critique: ...
    def rebuttal(self, brief: Brief, draft: SpecialistDraft, critique: Critique) -> Rebuttal: ...
    def arbitrator(
        self, brief: Brief, draft: SpecialistDraft, critique: Critique, rebuttal: Rebuttal | None
    ) -> FinalVerdict: ...


# Adding a playbook means adding a rubric here (and a detector in core/screening.py), not an agent.
RUBRICS: dict[Playbook, str] = {
    Playbook.MINERVINI: """\
Question: are this market leader's fundamentals intact?
1. Check recent filings for revenue growth and whether any earnings acceleration is genuine.
2. Check for dilution: at-the-market programs, shelf offerings, secondary offerings. If you find one,
   search the news to size it against market cap.
3. Check customer concentration and loss of major customers.
Guide: fresh dilution that is material to market cap -> downgrade. Earnings growth that comes from a
one-time item while revenue slows -> veto. Fundamentals intact -> keep.""",
    Playbook.QULLAMAGGIE: """\
Question: is there a real company-specific catalyst, or is this a pump or a sympathy move?
1. Search company news for the catalyst behind the move.
2. If there is no company news, search the listed peers for a recent blowout report.
3. Check filings for going-concern language, reverse splits and serial dilution.
Guide: a gap with no company news right after a peer's strong report is a sympathy move -> downgrade.
Going-concern doubt together with a recent reverse split -> veto. Real catalyst or genuine revenue
acceleration -> keep.""",
    Playbook.BONDE: """\
Question: is the surprise genuinely new, and is the short holding window (five sessions) clear?
1. Search company news and compare dates: was the same story already covered before today?
2. Check the calendar for earnings, FDA decisions and lockup expirations inside the window.
3. Check how neglected the stock was before the surprise.
Guide: raised guidance in a neglected stock -> keep. News that leaked and was widely covered earlier ->
downgrade. A binary event inside the holding window -> downgrade.""",
}
