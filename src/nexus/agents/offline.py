"""Rule-based stand-in for the trio. No model is involved.

It lets the whole pipeline (graph, MCP, stores, audit, approval) run and be tested with no API key.
It recognises a fixed list of phrases, so its results say nothing about how well Claude reasons. Like
the real trio, it must quote evidence verbatim and passes through the same citation audit.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from nexus.agents.evidence import EvidenceTools
from nexus.agents.trio import Brief
from nexus.models import (
    Citation, Critique, EvidenceItem, FinalVerdict, Objection, Playbook, Rebuttal, SpecialistDraft, Verdict,
)


@dataclass(frozen=True)
class Signal:
    name: str
    pattern: str
    verdict: Verdict
    playbooks: frozenset[Playbook]  # whose rubric checks for it; the Challenger checks them all
    claim: str


_ALL = frozenset(Playbook)
_M, _Q, _B = (frozenset({p}) for p in Playbook)
K, D, V = Verdict.KEEP, Verdict.DOWNGRADE, Verdict.VETO

SIGNALS = [
    Signal("dilution", r"at-the-market offering", D, _M, "A fresh at-the-market offering dilutes holders"),
    Signal("one_time", r"one-time tax benefit", D, _M, "Earnings growth comes from a one-time item"),
    Signal("slowing", r"revenue growth slowed", D, _M, "Revenue growth is slowing"),
    Signal("customer", r"reducing orders", D, _ALL, "A major customer is reducing orders"),
    Signal("going_concern", r"substantial doubt about", V, _Q, "Filings disclose going-concern doubt"),
    Signal("reverse_split", r"reverse split", D, _Q, "The company recently did a reverse split"),
    Signal("no_news", r"No company-specific news was found", D, _Q, "There is no company-specific catalyst"),
    Signal("leaked", r"widely reported|people familiar with the matter", D, _B, "The story was already public before the move"),
    Signal("binary_event", r"^(FDA|LOCKUP) on ", D, _B, "A binary event falls near the holding window"),
    Signal("guidance", r"raised its full-year guidance", K, _ALL, "The company raised guidance"),
    Signal("growth", r"revenue grew", K, _ALL, "Revenue is growing"),
]
Match = tuple[Signal, Citation]


def _sentence(text: str, start: int, end: int) -> str:
    left = max(text.rfind(". ", 0, start) + 2 if ". " in text[:start] else 0, text.rfind("\n", 0, start) + 1)
    stops = [i for i in (text.find(". ", end), text.find("\n", end)) if i != -1]
    return text[left : min(stops) if stops else len(text)].strip()


def _scan(items: list[EvidenceItem], ticker: str) -> list[Match]:
    found = []
    for signal in SIGNALS:
        for item in items:
            # Flagged items are never used as support; peers' news is not this company's news.
            if item.injection_flags or item.ticker != ticker:
                continue
            m = re.search(signal.pattern, item.text, re.IGNORECASE | re.MULTILINE)
            if m:
                found.append((signal, Citation(evidence_id=item.id, quote=_sentence(item.text, *m.span()))))
                break
    return found


def _decide(matches: list[Match]) -> Verdict:
    names = {s.name for s, _ in matches}
    if {"one_time", "slowing"} <= names:
        return V
    return max((s.verdict for s, _ in matches), key=lambda v: v.severity, default=V)


def _bearish(matches: list[Match]) -> list[Match]:
    return [m for m in matches if m[0].verdict is not K]


class OfflineTrio:
    name = "offline-rules"

    def specialist(self, brief: Brief, tools: EvidenceTools) -> SpecialistDraft:
        c = brief.candidate
        news = tools.run("search_news", {"ticker": c.ticker}, "What company news explains this move?")
        if c.playbook is Playbook.QULLAMAGGIE and "No company-specific news" in news[0].text:
            for peer in c.peers:
                tools.run("search_news", {"ticker": peer}, f"No catalyst found. Did {peer} report something?")
        tools.run("get_filing", {"ticker": c.ticker, "query": "going concern reverse split offering one-time tax benefit revenue"},
                  "Do recent filings contradict the story?")
        matches = [m for m in _scan(brief.packet.items, c.ticker) if c.playbook in m[0].playbooks]
        verdict = _decide(matches)
        relevant = (_bearish(matches) if verdict is not K else matches) or matches
        return SpecialistDraft(
            verdict=verdict,
            rationale="; ".join(s.claim for s, _ in relevant) or "No supporting evidence was found",
            citations=[cite for _, cite in relevant] or [self._fallback_citation(brief)],
        )

    def challenger(self, brief: Brief, draft: SpecialistDraft) -> Critique:
        matches = _scan(brief.packet.items, brief.candidate.ticker)
        proposed = max(draft.verdict, _decide(matches), key=lambda v: v.severity)
        seen = {c.quote for c in draft.citations}
        missed = [m for m in _bearish(matches) if m[1].quote not in seen]
        return Critique(
            proposed_verdict=proposed,
            summary="The draft skipped cited risks" if missed else "The draft covers the risks in the packet",
            objections=[Objection(claim=s.claim, citation=c) for s, c in missed],
        )

    def rebuttal(self, brief: Brief, draft: SpecialistDraft, critique: Critique) -> Rebuttal:
        return Rebuttal(concedes=bool(critique.objections), argument="The cited objections are valid",
                        citations=[o.citation for o in critique.objections])

    def arbitrator(
        self, brief: Brief, draft: SpecialistDraft, critique: Critique, rebuttal: Rebuttal | None
    ) -> FinalVerdict:
        verdict = max(draft.verdict, critique.proposed_verdict, key=lambda v: v.severity)
        matches = _scan(brief.packet.items, brief.candidate.ticker)
        support = [m for m in matches if (m[0].verdict is K) == (verdict is K)] or matches
        mixed = len({m[0].verdict is K for m in matches}) == 2
        return FinalVerdict(
            verdict=verdict,
            rationale="; ".join(s.claim for s, _ in support) or draft.rationale,
            confidence=0.8 - 0.1 * bool(critique.objections) - 0.1 * (mixed and verdict is D),
            conflicting_evidence=mixed,
            citations=[c for _, c in support] or draft.citations,
        )

    @staticmethod
    def _fallback_citation(brief: Brief) -> Citation:
        item = brief.packet.items[0]
        return Citation(evidence_id=item.id, quote=item.text.splitlines()[0])
