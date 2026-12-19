"""The numbered evidence packet and the validated tool executor that fills it."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from pydantic import AwareDatetime, BaseModel, Field, ValidationError

from nexus.config import RULES
from nexus.mcp_client import ScopedTools, ToolError
from nexus.models import Candidate, EvidenceItem
from nexus.safety.guards import neutralise, scan_for_injection, wrap_untrusted


class Quote(BaseModel):
    ticker: str
    price: float = Field(gt=0, lt=1e7, allow_inf_nan=False)
    timestamp: AwareDatetime


class Article(BaseModel):
    ticker: str
    published_at: AwareDatetime
    headline: str = Field(min_length=1, max_length=1_000)
    body: str = Field(max_length=20_000)


class Excerpt(BaseModel):
    ticker: str
    doc_type: str
    section: str
    filed_at: AwareDatetime
    text: str = Field(min_length=1, max_length=20_000)


class Event(BaseModel):
    ticker: str
    kind: str
    date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    description: str = Field(max_length=1_000)


class EvidencePacket:
    """Tool observations, numbered E1, E2, ... Agents may cite only what is in here."""

    def __init__(self, items: list[EvidenceItem] | None = None) -> None:
        self.items = list(items or [])

    def add(self, source: str, ticker: str, text: str, timestamp: datetime | None = None) -> EvidenceItem:
        text = neutralise(text.strip())
        for item in self.items:
            if (item.source, item.ticker, item.text) == (source, ticker, text):
                return item
        item = EvidenceItem(id=f"E{len(self.items) + 1}", source=source, ticker=ticker, timestamp=timestamp,
                            text=text, injection_flags=scan_for_injection(text))
        self.items.append(item)
        return item


class EvidenceTools:
    """Runs one read-only tool call for an agent and turns the validated result into evidence.

    Scope is enforced here, not in the prompt: only the candidate and its listed peers can be
    queried, and ``not_before`` can be tightened by the model but never loosened.
    """

    def __init__(self, tools: ScopedTools, packet: EvidencePacket, candidate: Candidate, now: datetime) -> None:
        self.tools, self.packet, self.candidate, self.now = tools, packet, candidate, now
        self.scope = {candidate.ticker, *candidate.peers}
        self.dropped = 0
        self.found_news = False  # did any search return a real article?
        self.trace: list[dict[str, Any]] = []

    def _not_before(self, requested: str | None, days: int) -> datetime:
        floor = self.now - timedelta(days=days)
        try:
            parsed = datetime.fromisoformat(requested) if requested else floor
            return max(parsed, floor) if parsed.tzinfo else floor
        except ValueError:
            return floor

    def _valid(self, model: type[BaseModel], rows: Any, ticker: str, stamp: str | None, floor: datetime | None) -> list[Any]:
        """Schema, ownership and freshness checks. Bad records are dropped and counted."""
        good = []
        for row in rows if isinstance(rows, list) else []:
            try:
                record = model.model_validate(row)
            except ValidationError:
                self.dropped += 1
                continue
            when = getattr(record, stamp) if stamp else None
            if record.ticker != ticker or (when and floor and not floor <= when <= self.now):
                self.dropped += 1
                continue
            good.append(record)
        return good

    def run(self, name: str, arguments: dict[str, Any], thought: str = "") -> list[EvidenceItem]:
        ticker = str(arguments.get("ticker", self.candidate.ticker)).upper()
        if ticker not in self.scope:
            raise ToolError(f"{ticker} is out of scope; allowed: {', '.join(sorted(self.scope))}")
        args = {**arguments, "ticker": ticker}
        add = self.packet.add
        found: list[EvidenceItem] = []
        if name == "search_news":
            floor = self._not_before(args.get("not_before"), RULES.news_freshness_days)
            args["not_before"] = floor.isoformat()
            rows = self._valid(Article, self.tools.call(name, **args).get("articles"), ticker, "published_at", floor)
            found = [add(name, ticker, f"{a.headline}\n{a.body}", a.published_at) for a in rows]
            self.found_news |= bool(found)
            if not found:
                found = [add(name, ticker, f"No company-specific news was found for {ticker} since {floor.date()}.")]
        elif name == "get_filing":
            floor = self._not_before(args.get("not_before"), RULES.filing_freshness_days)
            args["not_before"] = floor.isoformat()
            rows = self._valid(Excerpt, self.tools.call(name, **args).get("excerpts"), ticker, "filed_at", floor)
            found = [add(name, ticker, f"[{x.doc_type} - {x.section}]\n{x.text}", x.filed_at) for x in rows]
            if not found:
                found = [add(name, ticker, f"No matching filing excerpts were found for {ticker} since {floor.date()}.")]
        elif name == "get_earnings_calendar":
            result = self.tools.call(name, **args)
            if not result.get("available"):
                found = [add(name, ticker, f"No event calendar is available for {ticker}; event risk is unknown.")]
            else:
                rows = self._valid(Event, result.get("events"), ticker, None, None)
                found = [add(name, ticker, f"{e.kind.upper()} on {e.date}: {e.description}") for e in rows]
                if not found:
                    found = [add(name, ticker, f"No scheduled events were found for {ticker} in the requested horizon.")]
        elif name == "get_quote":
            quote = Quote.model_validate(self.tools.call(name, **args))
            found = [add(name, ticker, f"{ticker} last traded at {quote.price:.2f}.", quote.timestamp)]
        else:
            self.tools.call(name, **args)  # raises ToolNotAllowed for anything off the allowlist
            raise ToolError(f"no evidence adapter for tool {name}")
        self.trace.append({"step": len(self.trace) + 1, "thought": thought, "tool": name, "arguments": args,
                           "observations": [e.id for e in found]})
        return found

    def run_for_model(self, name: str, arguments: dict[str, Any], thought: str = "") -> str:
        return wrap_untrusted(self.run(name, arguments, thought))
