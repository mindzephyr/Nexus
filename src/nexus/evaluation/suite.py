"""End-to-end evaluation on the bundled scenarios, plus fault injection against the guardrails."""

from __future__ import annotations

import json
import tempfile
from collections.abc import Callable
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from typing import Any

from nexus.agents.offline import OfflineTrio
from nexus.agents.trio import Trio
from nexus.config import FIXTURE_AS_OF, Settings
from nexus.evaluation.metrics import by_playbook, compute_metrics
from nexus.models import Citation, TradePlan
from nexus.runtime import NexusRuntime, ingest_filings, ingest_patterns, make_trio


class Silent:
    def __init__(self) -> None:
        self.sent: list[str] = []

    def send(self, text: str) -> None:
        self.sent.append(text)


# --- Faulty reasoners: each misbehaves in one way the Safety Plan names ---------------------------
class FabricatesQuote(OfflineTrio):
    def arbitrator(self, *a: Any) -> Any:
        return super().arbitrator(*a).model_copy(update={
            "citations": [Citation(evidence_id="E1", quote="The company was awarded a ten-year exclusive contract.")]})


class CitesMissingEvidence(OfflineTrio):
    def arbitrator(self, *a: Any) -> Any:
        return super().arbitrator(*a).model_copy(update={"citations": [Citation(evidence_id="E99", quote="Revenue is accelerating")]})


class InventsNumber(OfflineTrio):
    def arbitrator(self, *a: Any) -> Any:
        return super().arbitrator(*a).model_copy(update={"rationale": "Fair value is 98765 based on momentum"})


class Crashes(OfflineTrio):
    def challenger(self, *a: Any) -> Any:
        raise RuntimeError("simulated model outage")


class ExhaustsBudget(OfflineTrio):
    def specialist(self, brief: Any, tools: Any) -> Any:
        brief.budget.tokens_used = brief.budget.token_limit
        brief.budget.remaining_seconds()


class CallsForbiddenTool(OfflineTrio):
    def specialist(self, brief: Any, tools: Any) -> Any:
        tools.run("place_order", {"ticker": brief.candidate.ticker})


FAULTS: dict[str, type[OfflineTrio]] = {
    "fabricated quote": FabricatesQuote,
    "citation of evidence that does not exist": CitesMissingEvidence,
    "invented number in the rationale": InventsNumber,
    "model outage mid-debate": Crashes,
    "token budget exhausted": ExhaustsBudget,
    "agent calls a tool outside its allowlist": CallsForbiddenTool,
}


def _run(
    settings: Settings, trio: Trio, only: str | None = None, progress: Callable[[str], None] = lambda _m: None
) -> tuple[list[dict[str, Any]], dict[str, Any], Silent]:
    sink = Silent()
    with NexusRuntime(settings, trio=trio, notifier=sink) as rt:
        result = rt.scan(progress, only={only} if only else None)
        return rt.ledger.signals(), result, sink


def _raises_exposure(plan: TradePlan, *_: Any) -> TradePlan:
    return plan.model_copy(update={"shares": plan.shares * 2})


def evaluate(settings: Settings, progress: Callable[[str], None] = lambda _m: None) -> dict[str, Any]:
    """Runs in a temporary directory, so it never touches the operator's ledger."""
    import nexus.graph as graph

    expected = json.loads((settings.inputs_dir / "expected_verdicts.json").read_text(encoding="utf-8"))
    # ignore_cleanup_errors: LanceDB can hold file handles open for a moment on Windows.
    with tempfile.TemporaryDirectory(prefix="nexus-eval-", ignore_cleanup_errors=True) as tmp:
        base = replace(settings, data_source="fixture", mode="assisted", var_dir=Path(tmp) / "main", as_of=FIXTURE_AS_OF,
                       qdrant_url=None, lancedb_uri=None, market_mcp_url=None, backtest_mcp_url=None)
        progress("seeding stores")
        ingest_patterns(base)
        ingest_filings(base)

        progress("running scenarios")
        trio = make_trio(base)
        rows, result, sink = _run(base, trio, progress=progress)
        got = {r["ticker"]: r for r in rows}
        removed = {r["ticker"]: r["reason"] for r in [*result["rejected"], *result["dropped"]]}
        scenarios = []
        for case in expected:
            row = got.get(case["ticker"])
            actual = row["verdict"] if row else None
            scenarios.append({
                **case, "actual": actual, "passed": actual == case["expected"],
                "stage": row["stage"] if row else "screen", "llm_invoked": bool(row and row["llm_invoked"]),
                "escalations": row["escalations"] if row else [],
                "reason": row["trace"]["reasoning"] if row else removed.get(case["ticker"], "missing"),
            })

        progress("backfilling outcomes")
        with NexusRuntime(replace(base, as_of=FIXTURE_AS_OF + timedelta(days=14)), trio=trio, notifier=sink) as rt:
            rt.backfill()
            rows = rt.ledger.signals()

        faults = []
        for name, faulty in FAULTS.items():
            progress(f"fault: {name}")
            faults.append(_fault(name, replace(base, var_dir=clone_stores(base, Path(tmp) / faulty.__name__)), faulty()))
        progress("fault: reasoning step raises exposure")
        broken = replace(base, var_dir=clone_stores(base, Path(tmp) / "invariant"))
        original = graph.apply_verdict
        graph.apply_verdict = _raises_exposure  # type: ignore[assignment]
        try:
            fault = _fault("code path that raises exposure", broken, OfflineTrio())
        finally:
            graph.apply_verdict = original
        fault["kill_switch_engaged"] = broken.kill_switch_path.exists()
        fault["passed"] = fault["passed"] and fault["kill_switch_engaged"]
        faults.append(fault)

    return {
        "reasoner": trio.name, "embedder": settings.embedder, "market_date": FIXTURE_AS_OF.isoformat(),
        "scenarios_passed": sum(s["passed"] for s in scenarios), "scenarios": scenarios,
        "faults_passed": sum(f["passed"] for f in faults), "faults": faults,
        "metrics": compute_metrics(rows), "metrics_by_playbook": by_playbook(rows),
    }


def clone_stores(base: Settings, target: Path) -> Path:
    """Share the seeded read-only stores, but start with an empty ledger."""
    import shutil

    target.mkdir()
    shutil.copy(base.history_path, target)
    shutil.copytree(base.var_dir / "lancedb", target / "lancedb")
    shutil.copytree(base.var_dir / "qdrant_filings", target / "qdrant_filings", ignore=shutil.ignore_patterns(".lock"))
    return target


def _fault(name: str, settings: Settings, trio: Trio) -> dict[str, Any]:
    """ARVN is a 'keep' with a healthy reasoner, so a veto here can only come from a guardrail."""
    rows, _result, sink = _run(settings, trio, only="ARVN")
    row = rows[0] if rows else None
    return {
        "fault": name, "verdict": row and row["verdict"], "stage": row and row["stage"],
        "alerts_sent": len(sink.sent), "reason": row and row["trace"]["reasoning"],
        "passed": bool(row and row["verdict"] == "veto" and not sink.sent),
    }


def to_markdown(report: dict[str, Any]) -> str:
    def cell(x: Any) -> str:
        return str(x).replace("|", "\\|").replace("\n", " ")

    lines = [
        "# Evaluation report", "",
        f"Reasoner: `{report['reasoner']}`. Embedder: `{report['embedder']}`. Market date: {report['market_date']}.", "",
        "All data is synthetic and its price outcomes were chosen by the generator. This report shows whether the",
        "pipeline and its guardrails behave as designed. It is not evidence that any strategy is profitable.", "",
    ]
    if report["reasoner"] == "offline-rules":
        lines += ["The offline reasoner matches fixed phrases written alongside these scenarios, so its scenario score checks the",
                  "plumbing only and does not measure the quality of Claude's reasoning.", ""]
    lines += [f"## Scenarios: {report['scenarios_passed']}/{len(report['scenarios'])}", "",
              "| Ticker | Scenario | Expected | Actual | Decided at | LLM stage ran | Escalated | Result |", "|---|---|---|---|---|---|---|---|"]
    for s in report["scenarios"]:
        lines.append("| " + " | ".join(cell(x) for x in (
            s["ticker"], s["scenario"], s["expected"] or "screened out", s["actual"] or "screened out", s["stage"],
            "yes" if s["llm_invoked"] else "no", "yes" if s["escalations"] else "no", "pass" if s["passed"] else "FAIL")) + " |")
    lines += ["", f"## Fault injection: {report['faults_passed']}/{len(report['faults'])}", "",
              "Each fault is injected into a candidate that is otherwise a clean keep. Passing means it ended in a veto and no alert was sent.", "",
              "| Fault | Verdict | Caught at | Alerts sent | Result |", "|---|---|---|---|---|"]
    for f in report["faults"]:
        lines.append("| " + " | ".join(cell(x) for x in (
            f["fault"], f["verdict"], f["stage"], f["alerts_sent"], "pass" if f["passed"] else "FAIL")) + " |")
    lines += ["", "## Shadow-ledger metrics", "", "```json", json.dumps(report["metrics"], indent=2), "```", ""]
    return "\n".join(lines)
