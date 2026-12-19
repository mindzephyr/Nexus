"""Server 2: historical simulation, pattern analogs and position-size arithmetic. Read-only."""

from __future__ import annotations

import sqlite3
from dataclasses import asdict
from datetime import date
from functools import cache
from typing import Any

import pyarrow.parquet as pq
from mcp.server import MCPServer
from mcp.server.mcpserver import Context

from nexus.config import RULES, Settings
from nexus.core import backtest
from nexus.core.series import Series, series_from_rows
from nexus.mcp_servers.transport import serve
from nexus.models import Setup
from nexus.stores.patterns import PatternStore


def load_history(settings: Settings) -> dict[str, Series]:
    if not settings.history_path.exists():
        raise FileNotFoundError("historical database is missing; run `nexus seed` first")
    rows: dict[str, list[dict[str, Any]]] = {}
    for row in pq.read_table(settings.history_path).to_pylist():
        rows.setdefault(row.pop("ticker"), []).append(row)
    return {ticker: series_from_rows(ticker, bars) for ticker, bars in rows.items()}


def build_server(settings: Settings, **auth: Any) -> MCPServer:
    patterns = PatternStore(settings.pattern_uri)
    server = MCPServer("nexus-backtest", instructions="Read-only historical simulation. No order placement.", **auth)

    @cache
    def history() -> dict[str, Series]:
        return load_history(settings)

    def visible(as_of: str) -> date:
        """Never look past the server's own market date, whatever the caller asks for."""
        return min(date.fromisoformat(as_of), settings.market_date()) if as_of else settings.market_date()

    @server.tool()
    async def run_backtest(ctx: Context, ticker: str, strategy: str, as_of: str = "") -> dict[str, Any]:
        """Simulate a setup (VCP, HTF, EP, CB, MB) over every resolved historical signal: next-open
        entry, 5% hard stop, 20-session time exit. The sample is cross-sectional, because one ticker
        never has enough signals of its own."""
        signals = patterns.signals(Setup(strategy), visible(as_of))
        result = backtest.run_backtest(signals, history())
        await ctx.info(f"Backtest {strategy} for {ticker}: {result.trades} trades")
        return {"ticker": ticker, "strategy": strategy, "scope": "cross-sectional", **asdict(result)}

    @server.tool()
    def find_analogs(vector: list[float], setup_type: str, as_of: str = "") -> dict[str, Any]:
        """Nearest historical charts to a 42-dimensional pattern vector, with 5-day statistics."""
        return asdict(patterns.analogs(vector, Setup(setup_type), visible(as_of)))

    @server.tool()
    def calculate_position_size(entry: float, stop: float) -> dict[str, Any]:
        """Share count for the fixed position size, ignoring portfolio caps."""
        if not 0 < entry * (1 - RULES.hard_stop_pct) - 0.01 <= stop < entry:
            raise ValueError("stop must lie below entry and within the 5% hard stop")
        shares = int(RULES.position_notional // entry)
        return {"shares": shares, "notional": round(shares * entry, 2), "risk_dollars": round(shares * (entry - stop), 2)}

    @server.resource("portfolio://state", mime_type="application/json")
    def portfolio_state() -> str:
        """Open positions, read straight from the ledger in read-only mode."""
        if not settings.ledger_path.exists():
            return "[]"
        db = sqlite3.connect(f"{settings.ledger_path.as_uri()}?mode=ro", uri=True)
        try:
            return "[" + ",".join(r[0] for r in db.execute("SELECT body FROM positions WHERE status = 'open'")) + "]"
        finally:
            db.close()

    @server.prompt()
    def portfolio_status() -> str:
        """Operator workflow: portfolio status."""
        return "Read portfolio://state and summarise open positions, stops and unrealised profit."

    return server


if __name__ == "__main__":
    serve(build_server, 8102)
