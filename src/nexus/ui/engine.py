"""Runs Nexus for the web interface: one worker thread owns the runtime, and screens read snapshots.

Each session has its own folder under ``var/ui``, so the interface never touches the command line's
ledger. Starting a new session leaves the old folder in place.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from threading import Lock
from typing import Any

import httpx2

from nexus.config import FIXTURE_AS_OF, RULES, Settings
from nexus.data.providers import make_provider
from nexus.evaluation.metrics import compute_metrics
from nexus.runtime import NexusRuntime, OperatorError, ingest_filings, ingest_patterns, make_trio
from nexus.safety.guards import KillSwitch

log = logging.getLogger("nexus.ui")

NEMOTRON_MODELS = ("nemotron-3-nano:4b", "nemotron-3-nano:30b")
WEEKS = 2  # the synthetic prices continue for two weeks after the market date
CHART_SESSIONS = 90


class Busy(OperatorError):
    pass


class Engine:
    def __init__(self, settings: Settings) -> None:
        self.base = replace(
            settings, data_source="fixture", embedder="hash", mode="assisted", notifier="console", as_of=FIXTURE_AS_OF,
            qdrant_url=None, lancedb_uri=None, market_mcp_url=None, backtest_mcp_url=None)
        self.root = settings.var_dir / "ui"
        self.rt: NexusRuntime | None = None
        self.job: dict[str, Any] | None = None
        self.error = ""
        self.snapshot: dict[str, Any] = {"version": 0, "ready": False}
        self._version = 0
        self._stop = False
        self._lock = Lock()
        self._paused_at: float | None = None
        self._models: tuple[float, list[str]] = (0.0, [])
        self._pool = ThreadPoolExecutor(1, thread_name_prefix="nexus-ui")
        existing = sorted(self.root.glob("session-*/state.json"), key=lambda p: p.stat().st_mtime)
        self._begin("starting", lambda: self._open(existing[-1].parent if existing else self._new_folder()))

    # --- Worker ----------------------------------------------------------------------------------
    def _begin(self, kind: str, work: Callable[[], Any], **details: Any) -> Future:
        """Run ``work`` on the only worker thread. A second request is refused, never queued."""
        with self._lock:
            if self.job:
                raise Busy("Nexus is busy. Wait for the current step to finish.")
            self.job = {"kind": kind, "started": time.time(), **details}
            self.error, self._stop = "", False

        def run() -> Any:
            try:
                return work()
            except Exception as exc:
                log.warning("%s failed", kind, exc_info=True)
                self.error = str(exc) or type(exc).__name__
                raise
            finally:
                try:
                    if self.rt:
                        self._refresh()
                finally:
                    self.job = None

        return self._pool.submit(run)

    def _do(self, kind: str, work: Callable[[], Any]) -> Any:
        future = self._begin(kind, work)
        try:
            return future.result()
        finally:
            self.error = ""  # the caller reports this one directly

    # --- Session ---------------------------------------------------------------------------------
    def _new_folder(self) -> Path:
        return self.root / f"session-{datetime.now():%Y%m%d-%H%M%S-%f}"

    def _open(self, folder: Path) -> None:
        self._close_runtime()
        self.settings = replace(self.base, var_dir=folder)
        state_file = folder / "state.json"
        if state_file.exists():
            self.state = json.loads(state_file.read_text(encoding="utf-8"))
        else:
            ingest_patterns(self.settings)
            ingest_filings(self.settings)
            self.state = {"as_of": FIXTURE_AS_OF.isoformat(), "paused_seconds": 0.0, "outbox": [], "screened": {}}
            self._save()
        self._start_runtime()

    def _start_runtime(self) -> None:
        self._close_runtime()
        self.settings = replace(self.settings, as_of=date.fromisoformat(self.state["as_of"]))
        self.rt = NexusRuntime(self.settings, notifier=self)
        self.rt.deps.clock = self.clock
        self.rt.deps.on_stage = self._on_stage

    def _close_runtime(self) -> None:
        if self.rt:
            rt, self.rt = self.rt, None
            rt.__exit__()

    def _save(self) -> None:
        (self.settings.var_dir / "state.json").write_text(json.dumps(self.state), encoding="utf-8")

    def send(self, text: str) -> None:
        """Notifier protocol. Briefings are kept for the preview screen; nothing leaves the machine."""
        self.state["outbox"].append({"at": datetime.now(UTC).isoformat(), "text": text})
        self._save()

    def clock(self) -> datetime:
        """Approval clock. It stands still while an analysis runs, because nobody can decide until it
        ends and a slow local model would otherwise use up the approval window."""
        now = time.time()
        paused = self.state["paused_seconds"] + (now - self._paused_at if self._paused_at else 0)
        return datetime.fromtimestamp(now - paused, UTC)

    def _on_stage(self, stage: str) -> None:
        if self.job and self.job["kind"] == "analysis":
            self.job = {**self.job, "stage": stage, "stages": [*self.job["stages"], stage]}

    # --- Actions ---------------------------------------------------------------------------------
    def analyse(self, tickers: list[str], reasoner: str, model: str | None) -> None:
        known = [u["ticker"] for u in self.snapshot.get("universe", [])]
        chosen = [t for t in known if t in set(tickers)]
        if not chosen:
            raise OperatorError("choose at least one stock")
        if reasoner not in ("offline", "nemotron") or (reasoner == "nemotron" and model not in NEMOTRON_MODELS):
            raise OperatorError("unknown reasoner")
        if self.state["as_of"] != FIXTURE_AS_OF.isoformat():
            raise OperatorError("time has moved past the analysis date; start a new session to analyse again")
        self._begin("analysis", lambda: self._analyse(chosen, reasoner, model), tickers=chosen, done=[], ticker=None,
                    stage=None, stages=[], reasoner=reasoner, model=model)

    def _analyse(self, tickers: list[str], reasoner: str, model: str | None) -> None:
        assert self.rt and self.job
        self.rt.kill_switch.check()
        run = replace(self.settings, reasoner=reasoner, ollama_model=model or self.settings.ollama_model)
        self.rt.deps.settings, self.rt.deps.trio = run, make_trio(run)
        self._paused_at = time.time()
        try:
            for ticker in tickers:
                if self._stop:
                    break
                self.job = {**self.job, "ticker": ticker, "ticker_started": time.time(), "stage": None, "stages": []}
                result = self.rt.scan(only={ticker})
                for row in [*result["rejected"], *result["dropped"]]:
                    if row["ticker"] == ticker:
                        self.state["screened"][ticker] = row["reason"]
                self.job = {**self.job, "done": [*self.job["done"], ticker]}
                self._refresh()
        finally:
            self.state["paused_seconds"] += time.time() - self._paused_at
            self._paused_at = None
            self._save()

    def stop(self) -> None:
        self._stop = True
        if self.job:
            self.job = {**self.job, "stopping": True}

    def decide(self, signal_id: str, approve: bool, reason: str) -> dict[str, Any]:
        return self._do("decision", lambda: self.rt.decide(signal_id, approve, reason))

    def fill(self, signal_id: str, price: float, shares: int, override: str) -> dict[str, Any]:
        return self._do("fill", lambda: self.rt.record_fill(signal_id, price, shares, override).model_dump(mode="json"))

    def act(self, alert_id: str, done: bool, reason: str) -> dict[str, Any]:
        return self._do("alert", lambda: self.rt.act(alert_id, done, reason).model_dump(mode="json"))

    def advance(self) -> dict[str, Any]:
        def work() -> dict[str, Any]:
            day = date.fromisoformat(self.state["as_of"]) + timedelta(days=7)
            if day > FIXTURE_AS_OF + timedelta(days=7 * WEEKS):
                raise OperatorError("the synthetic prices end here; start a new session to begin again")
            self.rt.kill_switch.check()
            self.state["as_of"] = day.isoformat()
            self._save()
            self._start_runtime()
            return {"alerts": len(self.rt.monitor()), "outcomes": self.rt.backfill()}

        return self._do("advance", work)

    def reset(self) -> None:
        self._begin("starting", lambda: self._open(self._new_folder()))

    def kill(self, on: bool, reason: str) -> None:
        # Deliberately not sent through the worker: it must work in the middle of an analysis.
        switch = KillSwitch(self.settings.kill_switch_path)
        if on:
            switch.engage(reason.strip() or "engaged from the web interface")
        else:
            switch.release()

    # --- Views -----------------------------------------------------------------------------------
    def _refresh(self) -> None:
        rt = self.rt
        assert rt
        signals = []
        for row in rt.ledger.signals():
            trace = dict(row["trace"])
            if trace.get("candidate"):
                trace["candidate"] = {k: v for k, v in trace["candidate"].items() if k != "features"}
            expires = None
            if row["status"] == "awaiting_approval":
                expires = rt.graph.get_state(rt._thread(row["id"])).values.get("expires_at")
            signals.append({**row, "trace": trace, "expires_at": expires})
        portfolio = rt.ledger.portfolio()
        provider = make_provider(self.settings)
        universe = []
        for row in provider.universe():
            closes = [float(b["close"]) for b in provider.bars(row["ticker"])][-60:]
            universe.append({**row, "closes": closes, "screened_out": self.state["screened"].get(row["ticker"])})
        self._version += 1
        self.snapshot = {
            "version": self._version, "ready": True, "session": self.settings.var_dir.name, "as_of": self.state["as_of"],
            "can_advance": date.fromisoformat(self.state["as_of"]) < FIXTURE_AS_OF + timedelta(days=7 * WEEKS),
            "can_analyse": self.state["as_of"] == FIXTURE_AS_OF.isoformat(),
            "universe": universe, "signals": signals, "outbox": self.state["outbox"],
            "portfolio": {"equity": portfolio.equity, "start": self.settings.starting_equity, "drawdown": portfolio.drawdown_pct,
                          "open_risk": sum(p.open_risk for p in portfolio.positions),
                          "positions": [p.model_dump(mode="json") for p in portfolio.positions]},
            "alerts": [{"id": i, **a.model_dump(mode="json")} for i, a in rt.ledger.open_alerts()],
            "journal": rt.ledger.journal_entries(), "metrics": compute_metrics(rt.ledger.signals()),
            "rules": {"notional": RULES.position_notional, "stop": RULES.hard_stop_pct, "heat": RULES.max_portfolio_heat_pct,
                      "sector": RULES.max_sector_exposure_pct, "drawdown": RULES.max_drawdown_pct, "drift": RULES.max_quote_drift_pct},
        }

    def installed_models(self) -> list[str]:
        checked, models = self._models
        if time.time() - checked > 15:
            try:
                response = httpx2.get(f"{self.base.ollama_url.rstrip('/')}/api/tags", timeout=2)
                names = {m["name"] for m in response.json()["models"]}
                models = [m for m in NEMOTRON_MODELS if m in names]
            except (httpx2.HTTPError, ValueError, KeyError, TypeError):
                models = []
            self._models = (time.time(), models)
        return models

    def view(self) -> dict[str, Any]:
        snap, job = self.snapshot, self.job
        out = {**snap, "job": job, "error": self.error, "now": time.time(), "models": self.installed_models()}
        if snap["ready"]:
            switch = KillSwitch(self.settings.kill_switch_path)
            out["kill"] = {"on": switch.engaged, "reason": switch.reason}
            clock = self.clock()
            out["seconds_left"] = {
                s["id"]: max(0, round((datetime.fromisoformat(s["expires_at"]) - clock).total_seconds()))
                for s in snap["signals"] if s["expires_at"]}
        return out

    def chart(self, ticker: str) -> list[dict[str, Any]]:
        if ticker not in {u["ticker"] for u in self.snapshot.get("universe", [])}:
            raise LookupError(f"unknown stock {ticker}")
        return [{"date": str(b["date"]), "close": float(b["close"])} for b in make_provider(self.settings).bars(ticker)[-CHART_SESSIONS:]]

    def close(self) -> bool:
        """Returns False when a model call is still running and cannot be waited for."""
        self._stop = True
        if self.job:
            return False
        self._pool.submit(self._close_runtime).result(timeout=15)
        self._pool.shutdown()
        return True
