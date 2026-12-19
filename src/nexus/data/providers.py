"""Market data providers behind the market-data MCP server.

``FixtureProvider`` serves the bundled synthetic files. ``LiveProvider`` uses Alpaca market data and
SEC EDGAR. Neither has, or may ever gain, an order-placement method.
"""

from __future__ import annotations

import csv
import html
import json
import re
from datetime import UTC, date, datetime, timedelta
from typing import Any, Protocol

import httpx2

from nexus.config import Settings


class Provider(Protocol):
    def universe(self) -> list[dict[str, Any]]: ...
    def bars(self, ticker: str) -> list[dict[str, Any]]: ...
    def quote(self, ticker: str) -> dict[str, Any]: ...
    def news(self, ticker: str, not_before: datetime, limit: int) -> list[dict[str, Any]]: ...
    def filings(self, ticker: str) -> list[dict[str, Any]]: ...
    def events(self, ticker: str, until: date) -> list[dict[str, Any]] | None:
        """Scheduled events, or None when this provider has no calendar (unknown is not 'clear')."""


class FixtureProvider:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.dir = settings.inputs_dir
        self._bars: dict[str, list[dict[str, Any]]] | None = None

    def _load(self, name: str) -> list[dict[str, Any]]:
        return json.loads((self.dir / name).read_text(encoding="utf-8"))

    def universe(self) -> list[dict[str, Any]]:
        return self._load("universe.json")

    def bars(self, ticker: str) -> list[dict[str, Any]]:
        if self._bars is None:
            self._bars = {}
            with (self.dir / "bars.csv").open(encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    self._bars.setdefault(row.pop("ticker"), []).append(row)
        cutoff = self.settings.market_date().isoformat()
        return [r for r in self._bars.get(ticker, []) if r["date"] <= cutoff]

    def quote(self, ticker: str) -> dict[str, Any]:
        # var/quote_overrides.json lets a reviewer simulate price drift at approval time.
        override = self.settings.var_dir / "quote_overrides.json"
        prices = json.loads(override.read_text(encoding="utf-8")) if override.exists() else {}
        bars = self.bars(ticker)
        if not bars:
            raise LookupError(f"unknown ticker {ticker}")
        return {"ticker": ticker, "price": float(prices.get(ticker, bars[-1]["close"])),
                "timestamp": self.settings.market_now().isoformat()}

    def news(self, ticker: str, not_before: datetime, limit: int) -> list[dict[str, Any]]:
        now = self.settings.market_now()
        rows = [n for n in self._load("news.json")
                if n["ticker"] == ticker and not_before <= datetime.fromisoformat(n["published_at"]) <= now]
        return sorted(rows, key=lambda n: n["published_at"], reverse=True)[:limit]

    def filings(self, ticker: str) -> list[dict[str, Any]]:
        # Future-dated filings are ingested and hidden by the as-of filter at query time.
        return [f for f in self._load("filings.json") if f["ticker"] == ticker]

    def events(self, ticker: str, until: date) -> list[dict[str, Any]] | None:
        start = self.settings.market_date().isoformat()
        return [e for e in self._load("events.json")
                if e["ticker"] == ticker and start <= e["date"] <= until.isoformat()]


class LiveProvider:
    """Alpaca (bars, trades, news) and SEC EDGAR (filings). ``universe.json`` supplies the watchlist."""

    DATA = "https://data.alpaca.markets"
    FORMS = ("10-K", "10-Q", "8-K", "S-3", "424B5")

    def __init__(self, settings: Settings, client: httpx2.Client | None = None) -> None:
        if not (settings.alpaca_key_id and settings.alpaca_secret_key):
            raise ValueError("live data needs APCA_API_KEY_ID and APCA_API_SECRET_KEY")
        if not settings.sec_user_agent:
            raise ValueError("SEC EDGAR requires a descriptive NEXUS_SEC_USER_AGENT")
        self.settings = settings
        self.http = client or httpx2.Client(timeout=20)
        self._alpaca = {"APCA-API-KEY-ID": settings.alpaca_key_id, "APCA-API-SECRET-KEY": settings.alpaca_secret_key}
        self._sec = {"User-Agent": settings.sec_user_agent}
        self._ciks: dict[str, int] | None = None

    def _get(self, url: str, headers: dict[str, str], **params: Any) -> httpx2.Response:
        response = self.http.get(url, headers=headers, params=params or None)
        response.raise_for_status()
        return response

    def universe(self) -> list[dict[str, Any]]:
        return json.loads((self.settings.inputs_dir / "universe.json").read_text(encoding="utf-8"))

    def bars(self, ticker: str) -> list[dict[str, Any]]:
        start = self.settings.market_date() - timedelta(days=500)
        rows: list[dict[str, Any]] = []
        token: str | None = None
        while True:
            params = {"timeframe": "1Day", "start": start.isoformat(), "adjustment": "split", "limit": 1000}
            if token:
                params["page_token"] = token
            data = self._get(f"{self.DATA}/v2/stocks/{ticker}/bars", self._alpaca, **params).json()
            rows += [{"date": b["t"][:10], "open": b["o"], "high": b["h"], "low": b["l"], "close": b["c"],
                      "volume": b["v"]} for b in data.get("bars") or []]
            token = data.get("next_page_token")
            if not token:
                return rows

    def quote(self, ticker: str) -> dict[str, Any]:
        trade = self._get(f"{self.DATA}/v2/stocks/{ticker}/trades/latest", self._alpaca).json()["trade"]
        return {"ticker": ticker, "price": float(trade["p"]), "timestamp": trade["t"]}

    def news(self, ticker: str, not_before: datetime, limit: int) -> list[dict[str, Any]]:
        data = self._get(f"{self.DATA}/v1beta1/news", self._alpaca, symbols=ticker, limit=limit,
                         start=not_before.isoformat().replace("+00:00", "Z")).json()
        return [{"id": str(n["id"]), "ticker": ticker, "published_at": n["created_at"], "headline": n["headline"],
                 "body": n.get("summary") or "", "source": n.get("source", "")} for n in data.get("news", [])]

    def filings(self, ticker: str) -> list[dict[str, Any]]:
        if self._ciks is None:
            table = self._get("https://www.sec.gov/files/company_tickers.json", self._sec).json()
            self._ciks = {row["ticker"]: row["cik_str"] for row in table.values()}
        cik = self._ciks.get(ticker)
        if cik is None:
            return []
        recent = self._get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json", self._sec).json()["filings"]["recent"]
        cutoff = (datetime.now(UTC).date() - timedelta(days=180)).isoformat()
        out = []
        for form, filed, accession, document in zip(
            recent["form"], recent["filingDate"], recent["accessionNumber"], recent["primaryDocument"], strict=True
        ):
            if form not in self.FORMS or filed < cutoff or not document:
                continue
            url = f"https://www.sec.gov/Archives/edgar/data/{cik}/{accession.replace('-', '')}/{document}"
            out.append({"id": accession, "ticker": ticker, "doc_type": form, "filed_at": f"{filed}T00:00:00+00:00",
                        "text": html_to_text(self._get(url, self._sec).text)})
        return out

    def events(self, ticker: str, until: date) -> list[dict[str, Any]] | None:
        return None


def html_to_text(raw: str) -> str:
    raw = re.sub(r"(?is)<(script|style|ix:header)\b.*?</\1>", " ", raw)
    raw = re.sub(r"(?i)</(p|div|tr|h\d|li)>|<br\s*/?>", "\n", raw)
    text = html.unescape(re.sub(r"<[^>]+>", " ", raw)).replace("\xa0", " ")
    lines = (re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines())
    return "\n".join(line for line in lines if line)


def make_provider(settings: Settings) -> Provider:
    return LiveProvider(settings) if settings.data_source == "live" else FixtureProvider(settings)
