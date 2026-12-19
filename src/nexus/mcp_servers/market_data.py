"""Server 1: market data, screening, news, filings and event calendar. Read-only."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from typing import Any

from mcp.server import MCPServer
from mcp.server.mcpserver import Context

from nexus.config import RULES, Settings
from nexus.core.screening import screen
from nexus.core.series import CorruptDataError, series_from_rows, sma
from nexus.data.providers import make_provider
from nexus.mcp_servers.transport import serve
from nexus.models import Setup
from nexus.stores.embeddings import make_embedder
from nexus.stores.filings import FilingStore


def build_server(settings: Settings, **auth: Any) -> MCPServer:
    provider = make_provider(settings)
    filings = FilingStore(settings, make_embedder(settings.embedder))
    server = MCPServer("nexus-market-data", instructions="Read-only market data. No order placement.", **auth)

    def parse_time(value: str) -> datetime:
        parsed = datetime.fromisoformat(value)
        if parsed.tzinfo is None:
            raise ValueError("not_before must be an ISO 8601 timestamp with a timezone")
        return parsed

    @server.tool()
    async def screen_candidates(
        ctx: Context, min_adr_percent: float = 0.0, price_above_50sma: bool = True, vcp_flag: bool = False
    ) -> dict[str, Any]:
        """Screen the universe through the trend gate and the Minervini, Qullamaggie and Bonde setups.
        vcp_flag=true returns Volatility Contraction Patterns only."""
        candidates, rejected, dropped = [], [], []
        for meta in provider.universe():
            ticker = meta["ticker"]
            try:
                s = series_from_rows(ticker, provider.bars(ticker))
            except CorruptDataError as exc:
                dropped.append({"ticker": ticker, "reason": str(exc)})
                continue
            result = screen(s)
            c = result.candidate
            if c is None:
                rejected.append({"ticker": ticker, "reason": result.reason})
            elif c.adr_percent < min_adr_percent:
                rejected.append({"ticker": ticker, "reason": f"ADR {c.adr_percent}% is below {min_adr_percent}%"})
            elif price_above_50sma and c.close <= sma(s.close, 50):
                rejected.append({"ticker": ticker, "reason": "below the 50-day moving average"})
            elif vcp_flag and c.setup is not Setup.VCP:
                rejected.append({"ticker": ticker, "reason": f"{c.setup} is not a VCP"})
            else:
                candidates.append({
                    "ticker": ticker, "adr_percent": c.adr_percent, "pattern": str(c.setup),
                    "sector": meta.get("sector", "Unknown"), "peers": meta.get("peers", []),
                    "market_cap": meta.get("market_cap"),
                })
        await ctx.info(f"Scanner found {len(candidates)} candidates")  # notifications/message
        return {"candidates": candidates, "rejected": rejected, "dropped": dropped}

    @server.tool()
    def get_ohlcv(ticker: str) -> dict[str, Any]:
        """Daily OHLCV bars for one ticker, oldest first."""
        return {"ticker": ticker, "bars": provider.bars(ticker)}

    @server.tool()
    def get_quote(ticker: str) -> dict[str, Any]:
        """Latest price for one ticker."""
        return provider.quote(ticker)

    @server.tool()
    def search_news(ticker: str, not_before: str, limit: int = 5) -> dict[str, Any]:
        """Company-specific news published since not_before (ISO 8601 with timezone), newest first.
        Call it for a peer ticker to check whether a move is only a sympathy move."""
        rows = provider.news(ticker, parse_time(not_before), max(1, min(limit, 10)))
        return {"ticker": ticker, "not_before": not_before, "articles": rows}

    @server.tool()
    def get_filing(ticker: str, query: str, not_before: str, section: str = "", limit: int = 4) -> dict[str, Any]:
        """Semantic search over one company's SEC filings (10-K, 10-Q, 8-K) filed since not_before.
        Optionally restrict to a section such as 'Risk Factors' or 'Results Of Operations'."""
        hits = filings.search(
            ticker, query, parse_time(not_before), settings.market_now(), section or None, max(1, min(limit, 8))
        )
        return {"ticker": ticker, "not_before": not_before, "excerpts": hits}

    @server.tool()
    def get_earnings_calendar(ticker: str, horizon_days: int = 30) -> dict[str, Any]:
        """Scheduled earnings, FDA decisions and lockup expirations within horizon_days.
        available=false means there is no calendar source: treat event risk as unknown, not clear."""
        rows = provider.events(ticker, settings.market_date() + timedelta(days=max(1, min(horizon_days, 120))))
        return {"ticker": ticker, "available": rows is not None, "events": rows or []}

    @server.resource("candles://{ticker}", mime_type="application/json")
    def candles(ticker: str) -> str:
        """Historical candle archive."""
        return json.dumps(provider.bars(ticker))

    @server.resource("template://vcp", mime_type="application/json")
    def vcp_template() -> str:
        """The frozen VCP and trend-template thresholds."""
        return json.dumps({k: getattr(RULES, k) for k in (
            "min_history_bars", "max_below_52w_high", "min_above_52w_low", "vcp_max_first_depth",
            "vcp_max_last_depth", "vcp_contraction_ratio", "vcp_max_below_pivot")})

    @server.prompt()
    def scan_market(playbook: str = "all") -> str:
        """Operator workflow: scan the market."""
        return f"Screen the universe for {playbook} setups with screen_candidates and summarise each candidate."

    return server


if __name__ == "__main__":
    serve(build_server, 8101)
