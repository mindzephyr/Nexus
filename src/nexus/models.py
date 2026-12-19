"""Typed contracts shared by every layer."""

from __future__ import annotations

from datetime import date, datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class Playbook(StrEnum):
    MINERVINI = "minervini"
    QULLAMAGGIE = "qullamaggie"
    BONDE = "bonde"


class Setup(StrEnum):
    VCP = "VCP"  # Volatility Contraction Pattern
    HTF = "HTF"  # High Tight Flag
    EP = "EP"  # Episodic Pivot
    CB = "CB"  # Consolidation Breakout
    MB = "MB"  # Momentum Burst


PLAYBOOK_FOR: dict[Setup, Playbook] = {
    Setup.VCP: Playbook.MINERVINI,
    Setup.HTF: Playbook.QULLAMAGGIE,
    Setup.EP: Playbook.QULLAMAGGIE,
    Setup.CB: Playbook.QULLAMAGGIE,
    Setup.MB: Playbook.BONDE,
}


class Verdict(StrEnum):
    KEEP = "keep"
    DOWNGRADE = "downgrade"
    VETO = "veto"

    @property
    def severity(self) -> int:
        return {"keep": 0, "downgrade": 1, "veto": 2}[self.value]


# --------------------------------------------------------------------------------------------------
# Deterministic outputs
# --------------------------------------------------------------------------------------------------
class Candidate(BaseModel):
    ticker: str
    setup: Setup
    playbook: Playbook
    sector: str = "Unknown"
    peers: list[str] = []
    market_cap: float | None = None
    market_date: date
    close: float
    pivot: float
    low_of_day: float
    atr: float
    adr_percent: float
    rvol: float
    gap_percent: float
    pct_below_52w_high: float
    features: list[float]


class EdgeReport(BaseModel):
    """Output of the backtest node: nearest-neighbour analogs plus a simulated strategy run."""

    setup: Setup
    analog_count: int
    analog_win_rate: float
    analog_expectancy_5d: float
    recent_expectancy_5d: float | None
    nearest_distance: float | None
    backtest_trades: int
    backtest_win_rate: float
    backtest_payoff_ratio: float
    backtest_expectancy_r: float


class TradePlan(BaseModel):
    """Every number the operator sees. Produced only by ``nexus.core.risk``."""

    model_config = ConfigDict(frozen=True)

    ticker: str
    setup: Setup
    playbook: Playbook
    sector: str
    entry: float
    stop: float
    stop_basis: str
    shares: int
    notional: float
    risk_dollars: float
    reference_price: float
    heat_after_pct: float
    sector_after_pct: float
    near_limit: bool
    notes: list[str] = []


class Position(BaseModel):
    id: str
    signal_id: str
    ticker: str
    sector: str
    playbook: Playbook
    shares: int
    avg_cost: float
    initial_notional: float
    initial_stop: float
    stop: float
    stop_set_on: date  # lows up to this date cannot trigger the current (raised) stop
    opened_on: date
    add_ons: int = 0
    trimmed: bool = False
    last_price: float
    thesis: str
    status: str = "open"

    @property
    def open_risk(self) -> float:
        return max(0.0, self.avg_cost - self.stop) * self.shares

    @property
    def unrealized_pct(self) -> float:
        return self.last_price / self.avg_cost - 1


class Portfolio(BaseModel):
    equity: float
    peak_equity: float
    positions: list[Position] = []

    @property
    def drawdown_pct(self) -> float:
        # Rounded so that a drawdown of exactly the limit counts as reaching it.
        return round(max(0.0, 1 - self.equity / self.peak_equity), 6) if self.peak_equity else 0.0


class LifecycleAction(StrEnum):
    EXIT_STOP = "exit_stop"
    EXIT_TIME = "exit_time_stop"
    EXIT_TRAIL = "exit_trailing_ma"
    TRIM = "trim"
    ADD = "add_on"
    REVIEW = "thesis_review"


class LifecycleAlert(BaseModel):
    position_id: str
    ticker: str
    action: LifecycleAction
    price: float
    shares: int
    new_stop: float | None = None
    reason: str
    escalated: bool = False


# --------------------------------------------------------------------------------------------------
# Evidence and agent outputs
# --------------------------------------------------------------------------------------------------
class EvidenceItem(BaseModel):
    id: str
    source: str
    ticker: str
    timestamp: datetime | None = None
    text: str
    injection_flags: list[str] = []


class _AgentOutput(BaseModel):
    # extra="forbid" is the schema half of "agents never emit prices, sizes or stops": there is no
    # field to put one in, and an unexpected field fails validation.
    model_config = ConfigDict(extra="forbid")


class Citation(_AgentOutput):
    evidence_id: str = Field(description="Id of the evidence item, for example E3")
    quote: str = Field(description="Exact contiguous text copied verbatim from that evidence item")


class SpecialistDraft(_AgentOutput):
    verdict: Verdict
    rationale: str = Field(description="Reasoning chain against the playbook rubric")
    citations: list[Citation]


class Objection(_AgentOutput):
    claim: str
    citation: Citation


class Critique(_AgentOutput):
    proposed_verdict: Verdict
    summary: str
    objections: list[Objection]


class Rebuttal(_AgentOutput):
    concedes: bool
    argument: str
    citations: list[Citation]


class FinalVerdict(_AgentOutput):
    verdict: Verdict
    rationale: str
    confidence: float = Field(
        ge=0, le=1, description="Probability that this verdict is the right call, from 0 to 1"
    )
    conflicting_evidence: bool = Field(
        description="True when credible cited evidence points in both directions"
    )
    citations: list[Citation]
