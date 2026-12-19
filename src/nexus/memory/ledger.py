"""SQLite long-term memory: shadow ledger, positions with their thesis, alerts, override journal."""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from nexus.config import RULES
from nexus.models import LifecycleAction, LifecycleAlert, Portfolio, Position, TradePlan

_SCHEMA = """
CREATE TABLE IF NOT EXISTS signals (
    id TEXT PRIMARY KEY, created_at TEXT NOT NULL, market_date TEXT NOT NULL,
    ticker TEXT NOT NULL, setup TEXT, playbook TEXT, verdict TEXT NOT NULL, confidence REAL,
    stage TEXT NOT NULL, status TEXT NOT NULL, price REAL, llm_invoked INTEGER NOT NULL,
    audit_passed INTEGER, unverified_claims INTEGER NOT NULL DEFAULT 0, fallback TEXT,
    specialist_verdict TEXT, challenger_verdict TEXT, escalations TEXT NOT NULL DEFAULT '[]',
    latency_s REAL, plan TEXT, trace TEXT NOT NULL, ret_1d REAL, ret_5d REAL, ret_10d REAL
);
CREATE TABLE IF NOT EXISTS positions (id TEXT PRIMARY KEY, status TEXT NOT NULL, body TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS alerts (
    id TEXT PRIMARY KEY, created_at TEXT NOT NULL, market_date TEXT NOT NULL, expires_at TEXT,
    position_id TEXT NOT NULL, action TEXT NOT NULL, status TEXT NOT NULL, body TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS journal (
    id INTEGER PRIMARY KEY, created_at TEXT NOT NULL, market_date TEXT NOT NULL, subject TEXT NOT NULL,
    ticker TEXT, action TEXT NOT NULL, decision TEXT NOT NULL, price REAL, shares INTEGER, reason TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS precedent_digests (signal_id TEXT PRIMARY KEY, digest TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value REAL NOT NULL);
"""

_JSON = ("escalations", "plan", "trace")


class Ledger:
    def __init__(self, path: Path, starting_equity: float) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Graph nodes may run on a worker thread; LangGraph runs our nodes one at a time.
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(_SCHEMA)
        self.starting_equity = starting_equity

    def close(self) -> None:
        self.db.close()

    def _run(self, sql: str, args: tuple | dict = ()) -> sqlite3.Cursor:
        with self.db:
            return self.db.execute(sql, args)

    # --- Shadow ledger ---------------------------------------------------------------------------
    def record_signal(self, row: dict[str, Any]) -> None:
        row = {k: json.dumps(v) if k in _JSON and v is not None else v for k, v in row.items()}
        names = ", ".join(row)
        # INSERT OR REPLACE keeps the node idempotent if a crash makes LangGraph re-run it.
        self._run(f"INSERT OR REPLACE INTO signals ({names}) VALUES ({', '.join(f':{k}' for k in row)})", row)

    def set_status(self, signal_id: str, status: str) -> None:
        self._run("UPDATE signals SET status = ? WHERE id = ?", (status, signal_id))

    def set_outcomes(self, signal_id: str, outcomes: dict[str, float]) -> None:
        for column, value in outcomes.items():
            assert column in {"ret_1d", "ret_5d", "ret_10d"}
            self._run(f"UPDATE signals SET {column} = ? WHERE id = ?", (value, signal_id))

    def signals(self, where: str = "1=1", args: tuple = ()) -> list[dict[str, Any]]:
        rows = self.db.execute(f"SELECT * FROM signals WHERE {where} ORDER BY created_at, rowid", args)
        return [{k: json.loads(r[k]) if k in _JSON and r[k] else r[k] for k in r.keys()} for r in rows]

    def signal(self, signal_id: str) -> dict[str, Any]:
        rows = self.signals("id = ?", (signal_id,))
        if not rows:
            raise LookupError(f"unknown signal {signal_id}")
        return rows[0]

    def recent_audit_failures(self, window: int = 20) -> int:
        rows = self.db.execute(
            "SELECT audit_passed FROM signals WHERE audit_passed IS NOT NULL ORDER BY created_at DESC LIMIT ?", (window,)
        ).fetchall()
        return sum(not r["audit_passed"] for r in rows)

    # --- Precedent integrity ---------------------------------------------------------------------
    def set_precedent_digest(self, signal_id: str, digest: str) -> None:
        self._run("INSERT OR REPLACE INTO precedent_digests VALUES (?, ?)", (signal_id, digest))

    def precedent_digest(self, signal_id: str) -> str | None:
        row = self.db.execute("SELECT digest FROM precedent_digests WHERE signal_id = ?", (signal_id,)).fetchone()
        return row["digest"] if row else None

    # --- Portfolio -------------------------------------------------------------------------------
    def positions(self, status: str = "open") -> list[Position]:
        rows = self.db.execute("SELECT body FROM positions WHERE status = ? ORDER BY rowid", (status,))
        return [Position.model_validate_json(r["body"]) for r in rows]

    def position(self, position_id: str) -> Position:
        row = self.db.execute("SELECT body FROM positions WHERE id = ?", (position_id,)).fetchone()
        if row is None:
            raise LookupError(f"unknown position {position_id}")
        return Position.model_validate_json(row["body"])

    def save_position(self, p: Position) -> None:
        self._run("INSERT INTO positions VALUES (?, ?, ?) ON CONFLICT(id) DO UPDATE SET status=excluded.status, body=excluded.body",
                  (p.id, p.status, p.model_dump_json()))

    def _meta(self, key: str, default: float) -> float:
        row = self.db.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else default

    def _set_meta(self, key: str, value: float) -> None:
        self._run("INSERT OR REPLACE INTO meta VALUES (?, ?)", (key, value))

    def portfolio(self) -> Portfolio:
        positions = self.positions()
        unrealized = sum((p.last_price - p.avg_cost) * p.shares for p in positions)
        equity = self.starting_equity + self._meta("realized_pnl", 0.0) + unrealized
        peak = max(equity, self._meta("peak_equity", self.starting_equity))
        self._set_meta("peak_equity", peak)
        return Portfolio(equity=equity, peak_equity=peak, positions=positions)

    def open_position(self, signal_id: str, plan: TradePlan, price: float, shares: int, day: date, thesis: str) -> Position:
        # The 5% hard stop is measured from the real fill, so a better fill cannot widen the risk.
        stop = round(max(plan.stop, price * (1 - RULES.hard_stop_pct)), 2)
        p = Position(
            id=f"P-{uuid.uuid4().hex[:6]}", signal_id=signal_id, ticker=plan.ticker, sector=plan.sector,
            playbook=plan.playbook, shares=shares, avg_cost=price, initial_notional=shares * price,
            initial_stop=stop, stop=stop, stop_set_on=day, opened_on=day, last_price=price, thesis=thesis,
        )
        self.save_position(p)
        return p

    def apply_fill(self, p: Position, alert: LifecycleAlert, price: float, shares: int, day: date) -> Position:
        """Record what the human did at their broker for one lifecycle alert."""
        if alert.action is LifecycleAction.ADD:
            if price <= p.avg_cost:
                raise ValueError("anti-averaging rule: an add-on cannot fill at or below average cost")
            p.avg_cost = (p.avg_cost * p.shares + price * shares) / (p.shares + shares)
            p.shares += shares
            p.add_ons += 1
        else:
            if shares > p.shares:
                raise ValueError("cannot sell more shares than are held")
            self._set_meta("realized_pnl", self._meta("realized_pnl", 0.0) + (price - p.avg_cost) * shares)
            p.shares -= shares
            p.trimmed = p.trimmed or alert.action is LifecycleAction.TRIM
            if p.shares == 0:
                p.status = "closed"
        if alert.new_stop and alert.new_stop > p.stop:
            p.stop, p.stop_set_on = alert.new_stop, day
        p.last_price = price
        self.save_position(p)
        return p

    # --- Lifecycle alerts ------------------------------------------------------------------------
    def add_alert(self, alert: LifecycleAlert, market_date: date, expires_at: datetime | None) -> str | None:
        """Store an alert unless an identical one is already open or was raised the same session."""
        duplicate = self.db.execute(
            "SELECT 1 FROM alerts WHERE position_id = ? AND action = ? AND CASE action WHEN 'thesis_review'"
            # Two different filings deserve two reviews; the same filing never asks twice.
            " THEN json_extract(body, '$.reason') = ? ELSE status = 'open' OR (market_date = ? AND status != 'expired') END",
            (alert.position_id, str(alert.action), alert.reason, market_date.isoformat()),
        ).fetchone()
        if duplicate:
            return None
        alert_id = f"A-{uuid.uuid4().hex[:6]}"
        self._run("INSERT INTO alerts VALUES (?, ?, ?, ?, ?, ?, 'open', ?)", (
            alert_id, datetime.now(UTC).isoformat(), market_date.isoformat(),
            expires_at.isoformat() if expires_at else None, alert.position_id, str(alert.action), alert.model_dump_json(),
        ))
        return alert_id

    def alert(self, alert_id: str) -> tuple[LifecycleAlert, str, datetime | None]:
        row = self.db.execute("SELECT * FROM alerts WHERE id = ?", (alert_id,)).fetchone()
        if row is None:
            raise LookupError(f"unknown alert {alert_id}")
        expires = datetime.fromisoformat(row["expires_at"]) if row["expires_at"] else None
        return LifecycleAlert.model_validate_json(row["body"]), row["status"], expires

    def open_alerts(self) -> list[tuple[str, LifecycleAlert]]:
        rows = self.db.execute("SELECT id, body FROM alerts WHERE status = 'open' ORDER BY rowid")
        return [(r["id"], LifecycleAlert.model_validate_json(r["body"])) for r in rows]

    def expire_alerts(self, now: datetime) -> None:
        self._run("UPDATE alerts SET status = 'expired' WHERE status = 'open' AND expires_at < ?", (now.isoformat(),))

    def close_alert(self, alert_id: str, status: str) -> None:
        self._run("UPDATE alerts SET status = ? WHERE id = ?", (status, alert_id))

    # --- Override journal ------------------------------------------------------------------------
    def journal(self, *, market_date: date, subject: str, action: str, decision: str, reason: str,
                ticker: str | None = None, price: float | None = None, shares: int | None = None) -> None:
        self._run(
            "INSERT INTO journal (created_at, market_date, subject, ticker, action, decision, price, shares, reason)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (datetime.now(UTC).isoformat(), market_date.isoformat(), subject, ticker, action, decision, price, shares, reason),
        )

    def journal_entries(self) -> list[dict[str, Any]]:
        return [dict(r) for r in self.db.execute("SELECT * FROM journal ORDER BY id")]
