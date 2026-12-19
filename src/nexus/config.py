"""Configuration.

Two deliberately separate objects:

* ``StrategyRules`` - the frozen trading rules. Not configurable through the environment: changing
  one is a policy exception and belongs in a reviewed code change or a journaled human override.
* ``Settings`` - deployment wiring (paths, credentials, transports), read from the environment.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_INPUTS = PROJECT_ROOT / "samples" / "inputs"

# Last session in the bundled synthetic dataset that the pipeline may "see" by default. Later
# sessions exist in the files only so outcomes can be backfilled by moving the as-of date.
FIXTURE_AS_OF = date(2026, 11, 20)


@dataclass(frozen=True)
class StrategyRules:
    # --- Structural trend gate (Minervini trend template) ---
    min_history_bars: int = 220
    ma_slope_lookback: int = 20
    max_below_52w_high: float = 0.25
    min_above_52w_low: float = 0.30

    # --- Setup triggers ---
    qullamaggie_min_adr_pct: float = 4.0
    ep_min_gap: float = 0.10
    ep_min_rvol: float = 2.0
    mb_min_gain: float = 0.04
    mb_min_rvol: float = 1.5
    cb_min_prior_move: float = 0.30
    cb_max_range: float = 0.15
    cb_min_rvol: float = 1.5
    htf_min_pole: float = 0.90
    htf_max_pullback: float = 0.25
    vcp_max_first_depth: float = 0.35
    vcp_max_last_depth: float = 0.10
    vcp_contraction_ratio: float = 0.85
    vcp_max_below_pivot: float = 0.05

    # --- Sizing and portfolio governance ---
    position_notional: float = 20_000.0
    hard_stop_pct: float = 0.05
    atr_stop_multiple: float = 2.0
    downgrade_size_factor: float = 0.5
    max_portfolio_heat_pct: float = 0.06
    max_sector_exposure_pct: float = 0.30
    max_gross_exposure_pct: float = 1.0
    max_drawdown_pct: float = 0.10
    near_limit_utilisation: float = 0.80

    # --- Pyramiding and lifecycle ---
    add_on_min_profit_pct: float = 0.05
    add_on_size_factor: float = 0.5
    max_add_ons: int = 2
    trim_at_r_multiple: float = 3.0
    trim_fraction: float = 1 / 3
    time_stop_max_gain_pct: float = 0.02
    time_stop_days: dict[str, int] = field(
        default_factory=lambda: {"minervini": 20, "qullamaggie": 10, "bonde": 5}
    )
    trailing_sma_days: dict[str, int] = field(
        default_factory=lambda: {"minervini": 50, "qullamaggie": 20, "bonde": 10}
    )

    # --- Edge verification ---
    analog_k: int = 15
    min_analogs: int = 8
    min_backtest_trades: int = 10
    max_analog_distance: float = 4.0
    backtest_horizon_days: int = 20

    # --- Approval ---
    alert_ttl_minutes: dict[str, int] = field(
        default_factory=lambda: {"minervini": 60, "qullamaggie": 30, "bonde": 15}
    )
    holding_window_days: dict[str, int] = field(
        default_factory=lambda: {"minervini": 20, "qullamaggie": 10, "bonde": 5}
    )
    max_quote_drift_pct: float = 0.02

    # --- Reasoning bounds and escalation ---
    max_react_steps: int = 6
    max_rebuttal_rounds: int = 1
    token_budget: int = 150_000
    filing_freshness_days: int = 120
    news_freshness_days: int = 45
    max_bar_age_days: int = 5
    min_confidence: float = 0.60
    strict_min_confidence: float = 0.75
    brier_alarm: float = 0.25
    min_outcomes_for_tuning: int = 20
    repeated_audit_failures: int = 3


RULES = StrategyRules()


def _opt(name: str) -> str | None:
    return os.environ.get(name, "").strip() or None


@dataclass
class Settings:
    mode: str = "shadow"  # shadow | assisted
    data_source: str = "fixture"  # fixture | live
    reasoner: str = "offline"  # offline | claude | nemotron
    embedder: str = "hash"  # hash | bge
    notifier: str = "console"  # console | telegram | discord
    var_dir: Path = PROJECT_ROOT / "var"
    inputs_dir: Path = SAMPLE_INPUTS
    starting_equity: float = 200_000.0
    as_of: date | None = None

    model: str = "claude-opus-5-5"
    effort: str = "medium"

    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "nemotron-3-nano:4b"
    ollama_num_ctx: int = 16_384
    ollama_think: bool = False
    # Wall-clock limit per candidate; past it the candidate is vetoed. 0 = default for the reasoner.
    latency_budget_seconds: float = 0

    qdrant_url: str | None = None
    qdrant_api_key: str | None = None
    lancedb_uri: str | None = None

    market_mcp_url: str | None = None
    backtest_mcp_url: str | None = None
    mcp_token: str | None = None

    telegram_bot_token: str | None = None
    telegram_chat_id: str | None = None
    discord_webhook_url: str | None = None

    alpaca_key_id: str | None = None
    alpaca_secret_key: str | None = None
    sec_user_agent: str | None = None

    def __post_init__(self) -> None:
        self.var_dir = Path(self.var_dir).resolve()
        self.inputs_dir = Path(self.inputs_dir).resolve()
        if self.as_of is None and self.data_source == "fixture":
            self.as_of = FIXTURE_AS_OF
        choices = {
            "mode": {"shadow", "assisted"},
            "data_source": {"fixture", "live"},
            "reasoner": {"offline", "claude", "nemotron"},
            "embedder": {"hash", "bge"},
            "notifier": {"console", "telegram", "discord"},
        }
        for name, allowed in choices.items():
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name} must be one of {sorted(allowed)}, got {getattr(self, name)!r}")

    @classmethod
    def from_env(cls) -> Settings:
        load_dotenv(PROJECT_ROOT / ".env")
        as_of = _opt("NEXUS_AS_OF")
        return cls(
            mode=_opt("NEXUS_MODE") or "shadow",
            data_source=_opt("NEXUS_DATA_SOURCE") or "fixture",
            reasoner=_opt("NEXUS_REASONER") or "offline",
            embedder=_opt("NEXUS_EMBEDDER") or "hash",
            notifier=_opt("NEXUS_NOTIFIER") or "console",
            var_dir=Path(_opt("NEXUS_VAR_DIR") or PROJECT_ROOT / "var"),
            inputs_dir=Path(_opt("NEXUS_INPUTS_DIR") or SAMPLE_INPUTS),
            starting_equity=float(_opt("NEXUS_STARTING_EQUITY") or 200_000),
            as_of=date.fromisoformat(as_of) if as_of else None,
            model=_opt("NEXUS_MODEL") or "claude-opus-5-5",
            effort=_opt("NEXUS_EFFORT") or "medium",
            ollama_url=_opt("NEXUS_OLLAMA_URL") or "http://localhost:11434",
            ollama_model=_opt("NEXUS_OLLAMA_MODEL") or "nemotron-3-nano:4b",
            ollama_num_ctx=int(_opt("NEXUS_OLLAMA_NUM_CTX") or 16_384),
            ollama_think=(_opt("NEXUS_OLLAMA_THINK") or "false").lower() in ("1", "true", "yes", "on"),
            latency_budget_seconds=float(_opt("NEXUS_LATENCY_BUDGET_SECONDS") or 0),
            qdrant_url=_opt("QDRANT_URL"),
            qdrant_api_key=_opt("QDRANT_API_KEY"),
            lancedb_uri=_opt("NEXUS_LANCEDB_URI"),
            market_mcp_url=_opt("NEXUS_MARKET_MCP_URL"),
            backtest_mcp_url=_opt("NEXUS_BACKTEST_MCP_URL"),
            mcp_token=_opt("NEXUS_MCP_TOKEN"),
            telegram_bot_token=_opt("TELEGRAM_BOT_TOKEN"),
            telegram_chat_id=_opt("TELEGRAM_CHAT_ID"),
            discord_webhook_url=_opt("DISCORD_WEBHOOK_URL"),
            alpaca_key_id=_opt("APCA_API_KEY_ID"),
            alpaca_secret_key=_opt("APCA_API_SECRET_KEY"),
            sec_user_agent=_opt("NEXUS_SEC_USER_AGENT"),
        )

    def server_env(self) -> dict[str, str]:
        """Environment for spawned MCP servers: only what a data server needs, so notification and
        Anthropic credentials never reach a subprocess."""
        values = {
            "NEXUS_DATA_SOURCE": self.data_source,
            "NEXUS_EMBEDDER": self.embedder,
            "NEXUS_VAR_DIR": str(self.var_dir),
            "NEXUS_INPUTS_DIR": str(self.inputs_dir),
            "NEXUS_STARTING_EQUITY": str(self.starting_equity),
            "NEXUS_AS_OF": self.as_of.isoformat() if self.as_of else None,
            "QDRANT_URL": self.qdrant_url,
            "QDRANT_API_KEY": self.qdrant_api_key,
            "NEXUS_LANCEDB_URI": self.lancedb_uri,
            "APCA_API_KEY_ID": self.alpaca_key_id,
            "APCA_API_SECRET_KEY": self.alpaca_secret_key,
            "NEXUS_SEC_USER_AGENT": self.sec_user_agent,
            "PYTHONUTF8": "1",
        }
        return {k: v for k, v in values.items() if v}

    def latency_budget(self) -> float:
        # A local model on a laptop CPU needs far longer than a hosted one.
        return self.latency_budget_seconds or (900.0 if self.reasoner == "nemotron" else 300.0)

    # --- Clocks. Market time decides what data is visible; wall time decides alert expiry. ---
    def market_date(self) -> date:
        return self.as_of or datetime.now(UTC).date()

    def market_now(self) -> datetime:
        if self.as_of:
            return datetime.combine(self.as_of, time(23, 59, 59), tzinfo=UTC)
        return datetime.now(UTC)

    # --- Paths ---
    @property
    def ledger_path(self) -> Path:
        return self.var_dir / "ledger.sqlite"

    @property
    def checkpoint_path(self) -> Path:
        return self.var_dir / "checkpoints.sqlite"

    @property
    def history_path(self) -> Path:
        return self.var_dir / "history.parquet"

    @property
    def kill_switch_path(self) -> Path:
        return self.var_dir / "KILL_SWITCH"

    @property
    def pattern_uri(self) -> str:
        return self.lancedb_uri or str(self.var_dir / "lancedb")
