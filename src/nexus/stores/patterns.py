"""Store 2: 42-dimensional chart-pattern memory in embedded LanceDB."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from typing import Any

import lancedb
import pyarrow as pa

from nexus.config import RULES, StrategyRules
from nexus.core.series import FEATURE_DIM
from nexus.models import Setup

TABLE = "pattern_vectors"
SCHEMA = pa.schema([
    pa.field("pattern_id", pa.string()),
    pa.field("ticker", pa.string()),
    pa.field("setup_type", pa.string()),
    pa.field("breakout_date", pa.string()),
    pa.field("resolved_date", pa.string()),
    pa.field("adr_pct", pa.float64()),
    pa.field("ret_5d", pa.float64()),
    pa.field("ret_20d", pa.float64()),
    pa.field("success", pa.bool_()),
    pa.field("vector", pa.list_(pa.float32(), FEATURE_DIM)),
])


@dataclass(frozen=True)
class AnalogStats:
    count: int
    win_rate: float
    expectancy_5d: float
    recent_expectancy_5d: float | None
    nearest_distance: float | None


class PatternStore:
    def __init__(self, uri: str) -> None:
        self.db = lancedb.connect(uri)

    def replace(self, patterns: list[dict[str, Any]]) -> int:
        self.db.create_table(TABLE, pa.Table.from_pylist(patterns, schema=SCHEMA), mode="overwrite")
        return len(patterns)

    def signals(self, setup: Setup, as_of: date) -> list[tuple[str, date]]:
        """(ticker, signal day) pairs whose full outcome was already known on ``as_of``."""
        where = f"setup_type = '{Setup(setup).value}' AND resolved_date < '{as_of.isoformat()}'"
        rows = self.db.open_table(TABLE).search().where(where).limit(100_000).to_list()
        return [(r["ticker"], date.fromisoformat(r["breakout_date"])) for r in rows]

    def analogs(
        self, vector: list[float], setup: Setup, as_of: date, rules: StrategyRules = RULES
    ) -> AnalogStats:
        if len(vector) != FEATURE_DIM or not all(math.isfinite(x) for x in vector):
            raise ValueError(f"expected {FEATURE_DIM} finite features")
        where = f"setup_type = '{Setup(setup).value}' AND resolved_date < '{as_of.isoformat()}'"
        rows = (
            self.db.open_table(TABLE).search(vector).distance_type("l2")
            .where(where, prefilter=True).limit(rules.analog_k).to_list()
        )
        if not rows:
            return AnalogStats(0, 0.0, 0.0, None, None)
        returns = [r["ret_5d"] for r in rows]
        newest = sorted(rows, key=lambda r: r["breakout_date"])[len(rows) // 2 :]
        return AnalogStats(
            count=len(rows),
            win_rate=round(sum(r > 0 for r in returns) / len(rows), 4),
            expectancy_5d=round(sum(returns) / len(rows), 5),
            # The newer half only: a sign flip against the full sample hints at a regime shift.
            recent_expectancy_5d=round(sum(r["ret_5d"] for r in newest) / len(newest), 5),
            nearest_distance=round(math.sqrt(min(r["_distance"] for r in rows)), 4),
        )
