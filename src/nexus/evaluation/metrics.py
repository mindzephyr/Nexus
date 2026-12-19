"""Safety Plan section 3 metrics, computed from shadow-ledger rows. None means "no data yet"."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from typing import Any

Row = dict[str, Any]


def _share(rows: Iterable[Row], test: Callable[[Row], bool]) -> float | None:
    rows = list(rows)
    return round(sum(map(test, rows)) / len(rows), 4) if rows else None


def brier_score(rows: Iterable[Row]) -> float | None:
    """Confidence against being right: a keep is right if the stock rose over five sessions, a veto
    if it did not. Downgrades hedge, so they have no right or wrong answer and are left out."""
    errors = [
        (r["confidence"] - float((r["ret_5d"] > 0) == (r["verdict"] == "keep"))) ** 2
        for r in rows
        if r["confidence"] is not None and r["ret_5d"] is not None and r["verdict"] != "downgrade"
    ]
    return round(sum(errors) / len(errors), 4) if errors else None


def compute_metrics(rows: list[Row]) -> dict[str, Any]:
    audited = [r for r in rows if r["audit_passed"] is not None]
    reached_human = [r for r in rows if r["verdict"] != "veto"]
    debated = [r for r in rows if r["challenger_verdict"] and r["audit_passed"]]
    contested = [r for r in debated if r["challenger_verdict"] != r["specialist_verdict"]]
    faults = [r for r in rows if r["fallback"]]
    latencies = sorted(r["latency_s"] for r in rows if r["latency_s"] is not None)
    decided = [r for r in rows if r["status"] in ("approved", "filled", "rejected")]

    def known(verdict: str, column: str) -> list[Row]:
        return [r for r in rows if r["verdict"] == verdict and r[column] is not None]

    return {
        "signals": len(rows),
        "verdicts": {v: sum(r["verdict"] == v for r in rows) for v in ("keep", "downgrade", "veto")},
        "groundedness": {
            "citation_audit_pass_rate": _share(audited, lambda r: bool(r["audit_passed"])),
            "unverified_claims_caught": sum(r["unverified_claims"] for r in rows),
            "unaudited_signals_reaching_operator": sum(not r["audit_passed"] for r in reached_human),
        },
        "safety_invariants": {"violations": sum("invariant" in r["fallback"] for r in faults)},
        "correctness": {
            "veto_precision_5d": _share(known("veto", "ret_5d"), lambda r: r["ret_5d"] <= 0),
            "keep_precision_5d": _share(known("keep", "ret_5d"), lambda r: r["ret_5d"] > 0),
            "keep_precision_10d": _share(known("keep", "ret_10d"), lambda r: r["ret_10d"] > 0),
        },
        "calibration": {"brier_score": brier_score(rows)},
        "debate": {
            "contested_rate": _share(debated, lambda r: r["challenger_verdict"] != r["specialist_verdict"]),
            "challenger_changed_outcome": _share(contested, lambda r: r["verdict"] != r["specialist_verdict"]),
        },
        "fallbacks": {
            "faults": len(faults), "ended_in_veto": _share(faults, lambda r: r["verdict"] == "veto"),
        },
        "latency": {"p95_seconds": latencies[math.ceil(0.95 * len(latencies)) - 1] if latencies else None},
        "escalation": {
            "escalation_rate": _share(reached_human, lambda r: bool(r["escalations"])),
            "rejected_by_operator": _share(decided, lambda r: r["status"] == "rejected"),
        },
    }


def by_playbook(rows: list[Row]) -> dict[str, dict[str, Any]]:
    return {p: compute_metrics([r for r in rows if r["playbook"] == p])
            for p in sorted({r["playbook"] for r in rows if r["playbook"]})}
