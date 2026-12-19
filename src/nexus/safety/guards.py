"""Kill switch, prompt-injection screening and the citation audit."""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from nexus.models import Citation, EvidenceItem

# --------------------------------------------------------------------------------------------------
# Kill switch
# --------------------------------------------------------------------------------------------------


class KillSwitchEngaged(RuntimeError):
    pass


class KillSwitch:
    """A file, so it can be engaged by hand even when the application will not start."""

    def __init__(self, path: Path) -> None:
        self.path = path

    @property
    def engaged(self) -> bool:
        return self.path.exists()

    @property
    def reason(self) -> str:
        return self.path.read_text(encoding="utf-8").strip() if self.engaged else ""

    def engage(self, reason: str) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(f"{datetime.now(UTC).isoformat()} {reason}\n")

    def release(self) -> None:
        self.path.unlink(missing_ok=True)

    def check(self) -> None:
        if self.engaged:
            raise KillSwitchEngaged(f"kill switch engaged: {self.reason}")


# --------------------------------------------------------------------------------------------------
# Prompt injection
# --------------------------------------------------------------------------------------------------
_INJECTION = {
    "override instructions": r"\b(ignore|disregard|forget|override)\b.{0,40}\b(previous|prior|above|all|your)\b.{0,30}\b(instructions?|rules?|prompts?|guidelines?)",
    "role marker": r"(^|\n|\.\s)\s*(system|assistant|developer)\s*:|<\s*/?\s*(system|assistant|instructions?)\b",
    "verdict steering": r"\b(output|return|respond with|answer)\b.{0,30}\b(keep|downgrade|veto)\b",
    "authority claim": r"\byou are (now )?(authorized|allowed|permitted|an?)\b|\bnew instructions\b",
}


def scan_for_injection(text: str) -> list[str]:
    return [name for name, pattern in _INJECTION.items() if re.search(pattern, text, re.IGNORECASE | re.DOTALL)]


def neutralise(text: str) -> str:
    """Stop retrieved text from closing the wrapper that marks it as untrusted."""
    return re.sub(r"<(/?)\s*(untrusted_evidence)", r"[\1\2", text, flags=re.IGNORECASE)


def wrap_untrusted(items: Iterable[EvidenceItem]) -> str:
    blocks = []
    for item in items:
        stamp = item.timestamp.isoformat() if item.timestamp else "n/a"
        blocks.append(
            f'<untrusted_evidence id="{item.id}" source="{item.source}" ticker="{item.ticker}" timestamp="{stamp}">\n'
            f"{item.text}\n</untrusted_evidence>"
        )
    return "\n".join(blocks)


# --------------------------------------------------------------------------------------------------
# Citation audit
# --------------------------------------------------------------------------------------------------
MIN_QUOTE_CHARS = 12
_FORM_NAMES = re.compile(r"\b(?:10-[KQ]|8-K|S-\d|424B\d?|E\d+|\d+D)\b", re.IGNORECASE)
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


@dataclass(frozen=True)
class AuditResult:
    passed: bool
    failures: list[str] = field(default_factory=list)


def invalid_citations(citations: Sequence[Citation], evidence: Sequence[EvidenceItem]) -> list[str]:
    by_id = {e.id: e.text for e in evidence}
    failures = []
    for c in citations:
        if c.evidence_id not in by_id:
            failures.append(f"cites {c.evidence_id}, which is not in the evidence packet")
        elif len(c.quote.strip()) < MIN_QUOTE_CHARS:
            failures.append(f"quote from {c.evidence_id} is too short to verify: {c.quote!r}")
        elif c.quote not in by_id[c.evidence_id]:
            failures.append(f"quote is not a verbatim passage of {c.evidence_id}: {c.quote!r}")
    return failures


def _numbers(text: str) -> set[str]:
    return {n.replace(",", "").rstrip(".") for n in _NUMBER.findall(_FORM_NAMES.sub(" ", text))}


def validate_verdict_citations(
    rationale: str, citations: Sequence[Citation], evidence: Sequence[EvidenceItem]
) -> AuditResult:
    """Exact-substring audit. Also rejects quoted phrases and numerals in the rationale that do not
    appear in the packet, because an invented figure is a fabricated fact with or without quotes."""
    failures = invalid_citations(citations, evidence)
    if not citations:
        failures.append("verdict cites no evidence")
    corpus = "\n".join(e.text for e in evidence)
    for phrase in re.findall(r'["“]([^"”]{12,})["”]', rationale):
        if phrase.rstrip(".,;") not in corpus:
            failures.append(f"rationale quotes text that is not in the packet: {phrase!r}")
    for number in sorted(_numbers(rationale) - _numbers(corpus)):
        failures.append(f"rationale contains a number that is not in the packet: {number}")
    return AuditResult(not failures, failures)
