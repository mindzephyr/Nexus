"""OHLCV container, strict validation, indicators and the 42-dimensional pattern vector."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np

MAX_PLAUSIBLE_VOLUME = 5e10
FEATURE_DIM = 42


class CorruptDataError(ValueError):
    """Raised for data that must be dropped outright rather than repaired."""


@dataclass(frozen=True)
class Series:
    ticker: str
    dates: list[date]
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray

    def __len__(self) -> int:
        return len(self.dates)

    def upto(self, n: int) -> Series:
        """First ``n`` bars, the only view a walk-forward step is allowed to see."""
        return Series(
            self.ticker, self.dates[:n], self.open[:n], self.high[:n], self.low[:n],
            self.close[:n], self.volume[:n],
        )

    def until(self, day: date) -> Series:
        return self.upto(sum(d <= day for d in self.dates))

    def rows(self) -> list[dict[str, Any]]:
        return [
            {
                "date": d.isoformat(),
                "open": round(float(o), 4), "high": round(float(h), 4),
                "low": round(float(lo), 4), "close": round(float(c), 4), "volume": float(v),
            }
            for d, o, h, lo, c, v in zip(
                self.dates, self.open, self.high, self.low, self.close, self.volume, strict=True
            )
        ]


def series_from_rows(ticker: str, rows: Iterable[Mapping[str, Any]]) -> Series:
    """Validate raw bars. One impossible bar rejects the whole series: nothing is repaired."""
    dates: list[date] = []
    columns: dict[str, list[float]] = {k: [] for k in ("open", "high", "low", "close", "volume")}
    for i, row in enumerate(rows):
        try:
            day = date.fromisoformat(str(row["date"])[:10])
            values = {k: float(row[k]) for k in columns}
        except (KeyError, TypeError, ValueError) as exc:
            raise CorruptDataError(f"{ticker}: bar {i} is malformed ({exc})") from exc
        if not all(math.isfinite(v) for v in values.values()):
            raise CorruptDataError(f"{ticker}: {day} has a non-finite value")
        if min(values["open"], values["high"], values["low"], values["close"]) <= 0:
            raise CorruptDataError(f"{ticker}: {day} has a non-positive price")
        if not 0 <= values["volume"] <= MAX_PLAUSIBLE_VOLUME:
            raise CorruptDataError(f"{ticker}: {day} has an impossible volume")
        if values["high"] < max(values["open"], values["close"], values["low"]) or values["low"] > min(
            values["open"], values["close"]
        ):
            raise CorruptDataError(f"{ticker}: {day} has an inconsistent high/low")
        if dates and day <= dates[-1]:
            raise CorruptDataError(f"{ticker}: {day} is out of order")
        dates.append(day)
        for k, v in values.items():
            columns[k].append(v)
    if not dates:
        raise CorruptDataError(f"{ticker}: no bars")
    return Series(ticker, dates, **{k: np.asarray(v, dtype=float) for k, v in columns.items()})


def sma(values: np.ndarray, n: int, offset: int = 0) -> float:
    """Simple moving average of the last ``n`` values, ending ``offset`` bars ago."""
    end = len(values) - offset
    if end < n:
        return math.nan
    return float(values[end - n : end].mean())


def atr(s: Series, n: int = 14) -> float:
    prev = s.close[-n - 1 : -1]
    high, low = s.high[-n:], s.low[-n:]
    true_range = np.maximum.reduce([high - low, np.abs(high - prev), np.abs(low - prev)])
    return float(true_range.mean())


def adr_percent(s: Series, n: int = 20) -> float:
    return float(((s.high[-n:] - s.low[-n:]) / s.close[-n:]).mean() * 100)


def high_52w(s: Series) -> float:
    return float(s.high[-252:].max())


def feature_vector(s: Series, pivot: float) -> list[float]:
    """Architecture section 6.3: 20 closes vs pivot, 20 volumes vs 50-day SMA, ADR, 52w distance."""
    if len(s) < 50:
        raise ValueError("feature vector needs at least 50 bars")
    closes = (s.close[-20:] - pivot) / pivot
    volumes = s.volume[-20:] / max(sma(s.volume, 50), 1.0)
    peak = high_52w(s)
    tail = [adr_percent(s) / 100, (peak - float(s.close[-1])) / peak]
    vector = [*closes.tolist(), *volumes.tolist(), *tail]
    assert len(vector) == FEATURE_DIM
    return [round(float(x), 6) for x in vector]
