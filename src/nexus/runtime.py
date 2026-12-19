"""Host application: wires MCP clients, stores, agents and the graph, and exposes operator actions."""

from __future__ import annotations

import asyncio
import logging
import re
import sqlite3
import time
from collections.abc import Callable
from contextlib import ExitStack
from datetime import UTC, datetime, timedelta
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command
from pydantic import BaseModel, Field, ValidationError

from nexus import mcp_client as mcp
from nexus.agents.evidence import Excerpt, Quote
from nexus.agents.trio import Trio
from nexus.config import RULES, Settings
from nexus.core.backtest import extract_patterns
from nexus.core.lifecycle import evaluate_position
from nexus.core.series import CorruptDataError, series_from_rows
from nexus.data.providers import make_provider
from nexus.graph import Deps, build_graph, fetch_series
from nexus.mcp_client import McpConnection, ScopedTools
from nexus.memory.ledger import Ledger
from nexus.models import LifecycleAction, LifecycleAlert, Portfolio, Position, TradePlan
from nexus.notify import Notifier, lifecycle_briefing, make_notifier
from nexus.safety.guards import KillSwitch
from nexus.stores.embeddings import make_embedder
from nexus.stores.filings import FilingStore
from nexus.stores.patterns import PatternStore
from nexus.stores.precedents import PrecedentStore

log = logging.getLogger("nexus.runtime")

MIN_REASON_CHARS = 10
# Outcomes where no decision was really made, so the next scan may build a fresh plan.
RETRYABLE = {"stale", "expired", "blocked", "undelivered"}
_THESIS_BREAKERS = re.compile(
    r"reducing orders|going concern|at-the-market offering|material weakness|restate(?:d|ment)|terminat\w+ (?:the )?agreement", re.I)


class OperatorError(ValueError):
    """The operator asked for something the rules do not allow."""


class ScreenRow(BaseModel):
    ticker: str = Field(pattern=r"^[A-Z][A-Z0-9.\-]{0,9}$")
    sector: str = "Unknown"
    peers: list[str] = []
    market_cap: float | None = Field(default=None, gt=0)


def make_trio(settings: Settings) -> Trio:
    if settings.reasoner == "claude":
        from nexus.agents.claude import ClaudeTrio

        return ClaudeTrio(settings)
    if settings.reasoner == "nemotron":
        from nexus.agents.nemotron import NemotronTrio

        return NemotronTrio(settings)
    from nexus.agents.offline import OfflineTrio

    return OfflineTrio()


# --------------------------------------------------------------------------------------------------
# Ingestion
# --------------------------------------------------------------------------------------------------
def ingest_filings(settings: Settings) -> int:
    provider = make_provider(settings)
    store = FilingStore(settings, make_embedder(settings.embedder))
    try:
        documents = [d for row in provider.universe() for d in provider.filings(row["ticker"])]
        return asyncio.run(store.ingest(documents))
    finally:
        store.close()


def ingest_patterns(settings: Settings) -> tuple[int, int]:
    """End-of-day pipeline: store history and mine it with the live screener. Returns (tickers, patterns)."""
    if settings.data_source == "live":
        provider, history = make_provider(settings), {}
        for row in provider.universe():
            try:
                history[row["ticker"]] = series_from_rows(row["ticker"], provider.bars(row["ticker"]))
            except CorruptDataError as exc:
                log.warning("history skipped: %s", exc)
    else:
        from nexus.data.synthetic import build_history

        history = build_history()
    rows = [{"ticker": t, **bar} for t, s in history.items() for bar in s.rows()]
    patterns = [p for s in history.values() for p in extract_patterns(s)]
    settings.var_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), settings.history_path)
    PatternStore(settings.pattern_uri).replace(patterns)
    return len(history), len(patterns)


# --------------------------------------------------------------------------------------------------
# Runtime
# --------------------------------------------------------------------------------------------------
class NexusRuntime:
    def __init__(
        self, settings: Settings, *, trio: Trio | None = None, notifier: Notifier | None = None,
        market: McpConnection | None = None, backtest: McpConnection | None = None,
    ) -> None:
        self.settings = settings
        self.kill_switch = KillSwitch(settings.kill_switch_path)
        settings.var_dir.mkdir(parents=True, exist_ok=True)
        with ExitStack() as stack:
            self.ledger = Ledger(settings.ledger_path, settings.starting_equity)
            stack.callback(self.ledger.close)
            self.precedents = PrecedentStore(settings, make_embedder(settings.embedder), self.ledger)
            stack.callback(self.precedents.close)
            market = market or mcp.connect(settings, "market_data", settings.market_mcp_url)
            stack.callback(market.close)
            backtest = backtest or mcp.connect(settings, "backtest", settings.backtest_mcp_url)
            stack.callback(backtest.close)
            checkpoints = sqlite3.connect(settings.checkpoint_path, check_same_thread=False)
            stack.callback(checkpoints.close)

            self.scanner = ScopedTools(market, mcp.SCANNER_TOOLS)
            self.watch = ScopedTools(market, mcp.MONITOR_TOOLS)
            self.notifier = notifier or make_notifier(settings)
            self.deps = Deps(
                settings=settings, scanner=self.scanner, backtest=ScopedTools(backtest, mcp.BACKTEST_TOOLS),
                research=ScopedTools(market, mcp.SPECIALIST_TOOLS), approval=ScopedTools(market, mcp.APPROVAL_TOOLS),
                trio=trio or make_trio(settings), precedents=self.precedents, ledger=self.ledger,
                notifier=self.notifier, kill_switch=self.kill_switch, portfolio=self.portfolio,
            )
            self.graph = build_graph(self.deps, SqliteSaver(checkpoints))
            self._stack = stack.pop_all()

    def __enter__(self) -> NexusRuntime:
        return self

    def __exit__(self, *_exc: object) -> None:
        self._stack.close()

    @staticmethod
    def _thread(signal_id: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": signal_id}}

    def portfolio(self) -> Portfolio:
        """Open positions plus today's approved-but-unfilled plans, which already claim risk budget."""
        portfolio = self.ledger.portfolio()
        today = self.settings.market_date()
        for row in self.ledger.signals("status = 'approved' AND market_date = ?", (today.isoformat(),)):
            plan = TradePlan.model_validate(row["plan"])
            portfolio.positions.append(Position(
                id=f"reserved-{row['id']}", signal_id=row["id"], ticker=plan.ticker, sector=plan.sector,
                playbook=plan.playbook, shares=plan.shares, avg_cost=plan.entry, initial_notional=plan.notional,
                initial_stop=plan.stop, stop=plan.stop, stop_set_on=today, opened_on=today, last_price=plan.entry, thesis="",
            ))
        return portfolio

    # --- Scan (supervisor) -----------------------------------------------------------------------
    def scan(
        self, progress: Callable[[str], None] = lambda _m: None, only: set[str] | None = None, **filters: Any
    ) -> dict[str, Any]:
        """Screen the universe over MCP, then run one checkpointed graph thread per candidate."""
        self.kill_switch.check()
        if check := getattr(self.deps.trio, "check", None):
            check()
        screened = self.scanner.call("screen_candidates", **filters)
        results, dropped = [], list(screened.get("dropped", []))
        day = self.settings.market_date().strftime("%Y%m%d")
        candidates = [c for c in screened["candidates"] if only is None or c.get("ticker") in only]
        for number, raw in enumerate(candidates, 1):
            try:
                row = ScreenRow.model_validate(raw)
            except ValidationError:
                dropped.append({"ticker": str(raw.get("ticker"))[:12], "reason": "malformed screener row"})
                continue
            signal_id = f"{row.ticker}-{day}"
            earlier = self.ledger.signals("ticker = ? AND substr(id, 1, ?) = ?", (row.ticker, len(signal_id), signal_id))
            if earlier:
                if earlier[-1]["status"] not in RETRYABLE and not earlier[-1]["fallback"]:
                    continue  # already decided this session
                signal_id = f"{signal_id}-R{len(earlier) + 1}"  # new record; the old one stays on file
            progress(f"reviewing {row.ticker} ({number} of {len(candidates)})")
            state = self.graph.invoke(
                {"signal_id": signal_id, "ticker": row.ticker, "meta": row.model_dump(), "started": time.time()},
                self._thread(signal_id),
            )
            saved = self.ledger.signals("id = ?", (signal_id,))
            results.append(saved[0] if saved else {
                "id": signal_id, "ticker": row.ticker, "verdict": "veto", "status": "unrecorded",
                "stage": state.get("veto_stage"), "fallback": state.get("fallback"), "escalations": [], "trace": {
                    "reasoning": state.get("veto_reason")}})
            if self.kill_switch.engaged:  # an invariant broke: stop, do not move on to the next ticker
                break
        return {"results": results, "rejected": screened.get("rejected", []), "dropped": dropped}

    # --- Human decisions -------------------------------------------------------------------------
    def pending(self) -> list[dict[str, Any]]:
        return self.ledger.signals("status = 'awaiting_approval'")

    def decide(self, signal_id: str, approve: bool, reason: str = "") -> dict[str, Any]:
        row = self.ledger.signal(signal_id)
        if row["status"] != "awaiting_approval":
            raise OperatorError(f"{signal_id} is {row['status']}, not awaiting approval")
        if not self.graph.get_state(self._thread(signal_id)).interrupts:
            raise OperatorError(f"{signal_id} has no paused approval to resume")
        if approve and row["escalations"] and len(reason.strip()) < MIN_REASON_CHARS:
            raise OperatorError("this signal is escalated: approving it requires a written reason")
        if not approve and not reason.strip():
            raise OperatorError("give a short reason for rejecting; it feeds the override journal")
        state = self.graph.invoke(
            Command(resume={"decision": "approve" if approve else "reject", "reason": reason.strip()}), self._thread(signal_id))
        return {"signal_id": signal_id, "status": state["status"], "detail": state["status_detail"]}

    def record_fill(self, signal_id: str, price: float, shares: int, override: str = "") -> Position:
        """Tell Nexus what was executed by hand. Deviating from the plan is a journaled override."""
        row = self.ledger.signal(signal_id)
        if row["status"] != "approved":
            raise OperatorError(f"{signal_id} is {row['status']}; only approved signals can be filled")
        plan = TradePlan.model_validate(row["plan"])
        if price <= plan.stop or shares < 1:
            raise OperatorError("fill must be above the stop, with at least one share")
        breaches = []
        if shares > plan.shares:
            breaches.append(f"{shares} shares exceeds the planned {plan.shares}")
        if price > plan.entry * (1 + RULES.max_quote_drift_pct):
            breaches.append(f"{price:.2f} chases the planned entry {plan.entry:.2f}")
        if breaches and len(override.strip()) < MIN_REASON_CHARS:
            raise OperatorError(f"policy exception ({'; '.join(breaches)}): needs an explicit override reason")
        day = self.settings.market_date()
        position = self.ledger.open_position(signal_id, plan, price, shares, day, row["trace"]["reasoning"])
        self.ledger.set_status(signal_id, "filled")
        self.ledger.journal(
            market_date=day, subject=position.id, ticker=plan.ticker, action="entry_fill",
            decision="policy_override" if breaches else "filled", price=price, shares=shares,
            reason=override.strip() or "filled as planned")
        return position

    # --- Lifecycle -------------------------------------------------------------------------------
    def monitor(self) -> list[tuple[str, LifecycleAlert]]:
        self.kill_switch.check()
        now = datetime.now(UTC)
        self.ledger.expire_alerts(now)
        day, raised = self.settings.market_date(), []
        for position in self.ledger.positions():
            try:
                s = fetch_series(self.watch, position.ticker, day)
                price = Quote.model_validate(self.watch.call("get_quote", ticker=position.ticker)).price
                position.last_price = price
                self.ledger.save_position(position)
                alerts = evaluate_position(position, s, price, self.portfolio())
                if not any(a.action.startswith("exit") for a in alerts):
                    alerts += self._thesis_alerts(position, price)
            except Exception as exc:
                # Losing sight of an open position is itself something the human must hear about.
                log.warning("monitoring %s failed", position.ticker, exc_info=True)
                alerts = [LifecycleAlert(
                    position_id=position.id, ticker=position.ticker, action=LifecycleAction.REVIEW, shares=0,
                    price=position.last_price, escalated=True,
                    reason=f"data feed failed ({type(exc).__name__}); check this position and its stop manually")]
            for alert in alerts:
                # Entries and trims go stale; an exit or a thesis review stays open until handled.
                perishable = alert.action in (LifecycleAction.ADD, LifecycleAction.TRIM)
                expires = now + timedelta(minutes=RULES.alert_ttl_minutes[position.playbook]) if perishable else None
                alert_id = self.ledger.add_alert(alert, day, expires)
                if alert_id:
                    raised.append((alert_id, alert))
                    if self.settings.mode == "assisted":
                        self.notifier.send(lifecycle_briefing(alert_id, alert, expires))
        return raised

    def _thesis_alerts(self, p: Position, price: float) -> list[LifecycleAlert]:
        """Compare filings made since entry with the reasons the position was opened."""
        opened = datetime.combine(p.opened_on, datetime.max.time(), tzinfo=UTC)
        rows = self.watch.call("get_filing", ticker=p.ticker, not_before=opened.isoformat(), limit=8,
                               query="customer reducing orders going concern offering restatement").get("excerpts", [])
        alerts = []
        for raw in rows:
            excerpt = Excerpt.model_validate(raw)
            match = _THESIS_BREAKERS.search(excerpt.text)
            if match:
                alerts.append(LifecycleAlert(
                    position_id=p.id, ticker=p.ticker, action=LifecycleAction.REVIEW, price=price, shares=0, escalated=True,
                    reason=f"{excerpt.doc_type} filed {excerpt.filed_at.date()} mentions \"{match.group(0)}\". Original thesis: {p.thesis}"))
        return alerts

    def act(self, alert_id: str, done: bool, reason: str = "", price: float | None = None, shares: int | None = None) -> Position:
        """Record the human's response to a lifecycle alert, including the decision to skip it."""
        alert, status, expires = self.ledger.alert(alert_id)
        if status != "open":
            raise OperatorError(f"{alert_id} is already {status}")
        position, day = self.ledger.position(alert.position_id), self.settings.market_date()
        if done and expires and datetime.now(UTC) > expires:
            self.ledger.close_alert(alert_id, "expired")
            raise OperatorError(f"{alert_id} has expired; run monitor again")
        if not done and len(reason.strip()) < MIN_REASON_CHARS:
            raise OperatorError("skipping an alert is an override and needs a written reason")
        if done and alert.action is not LifecycleAction.REVIEW:
            fill_price, fill_shares = price or alert.price, shares or alert.shares
            if fill_price <= 0 or fill_shares < 1:
                raise OperatorError("price and shares must be positive")
            if alert.action is LifecycleAction.ADD and fill_shares > alert.shares:
                raise OperatorError(f"add-on is capped at {alert.shares} shares")
            try:
                position = self.ledger.apply_fill(position, alert, fill_price, fill_shares, day)
            except ValueError as exc:
                raise OperatorError(str(exc)) from exc
            price, shares = fill_price, fill_shares
        self.ledger.close_alert(alert_id, "done" if done else "skipped")
        self.ledger.journal(
            market_date=day, subject=alert_id, ticker=alert.ticker, action=str(alert.action),
            decision="done" if done else "skipped", price=price or alert.price, shares=shares or alert.shares,
            reason=reason.strip() or "executed as advised")
        return position

    # --- Scheduled jobs --------------------------------------------------------------------------
    def backfill(self) -> int:
        """Attach realised 1-, 5- and 10-session outcomes to past verdicts, vetoes included."""
        updated, day = 0, self.settings.market_date()
        for row in self.ledger.signals("ret_10d IS NULL AND price IS NOT NULL AND market_date < ?", (day.isoformat(),)):
            try:
                s = fetch_series(self.watch, row["ticker"], day)
                start = [d.isoformat() for d in s.dates].index(row["market_date"])
            except (CorruptDataError, ValueError, mcp.ToolError) as exc:
                log.warning("backfill skipped %s: %s", row["id"], exc)
                continue
            outcomes = {f"ret_{n}d": round(float(s.close[start + n] / s.close[start]) - 1, 5)
                        for n in (1, 5, 10) if start + n < len(s)}
            if not outcomes:
                continue
            if row["ret_5d"] is None and "ret_5d" in outcomes:
                self.precedents.backfill(row["id"], outcomes["ret_5d"])
            self.ledger.set_outcomes(row["id"], outcomes)
            updated += 1
        return updated

    def override_costs(self) -> list[dict[str, Any]]:
        """For each trim, what selling then was worth against holding to now: did skipping pay?"""
        out = []
        for entry in self.ledger.journal_entries():
            if entry["action"] == "trim":
                price = Quote.model_validate(self.watch.call("get_quote", ticker=entry["ticker"])).price
                out.append({"alert": entry["subject"], "ticker": entry["ticker"], "decision": entry["decision"],
                            "value_of_trimming": round((entry["price"] - price) * entry["shares"], 2)})
        return out
