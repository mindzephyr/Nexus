"""Operator command line: ``nexus <command>`` or ``python -m nexus <command>``."""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import time
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

from nexus.config import FIXTURE_AS_OF, PROJECT_ROOT, Settings
from nexus.evaluation.metrics import by_playbook, compute_metrics
from nexus.mcp_client import ToolError
from nexus.notify import TelegramNotifier
from nexus.runtime import NexusRuntime, OperatorError, ingest_filings, ingest_patterns
from nexus.safety.guards import KillSwitch, KillSwitchEngaged
from nexus.stores.filings import StoreBusy

Say = Callable[[str], None]
# A local model takes minutes per candidate, so by default its demo covers one example of each outcome.
SHORT_DEMO = {"ARVN", "CYGN", "FLUX", "HELX", "KITE"}


def _progress(message: str) -> None:
    print(f"... {datetime.now():%H:%M:%S} {message}", file=sys.stderr, flush=True)


def seed(settings: Settings, say: Say) -> None:
    tickers, patterns = ingest_patterns(settings)
    say(f"Store 2: mined {patterns} patterns from {tickers} historical tickers")
    say(f"Store 1: indexed {ingest_filings(settings)} filing chunks")


def print_scan(result: dict[str, Any], say: Say) -> None:
    for r in result["results"]:
        flag = " [escalated]" if r["escalations"] else ""
        say(f"{r['id']:<16}{r.get('setup') or '-':<5}{r['verdict']:<10}{r['status']:<18}at {r['stage']}{flag}")
        say(f"    {r['trace']['reasoning']}")
    for r in result["rejected"]:
        say(f"{r['ticker']:<16}screened out: {r['reason']}")
    for r in result["dropped"]:
        say(f"{r['ticker']:<16}DROPPED: {r['reason']}")


def print_portfolio(rt: NexusRuntime, say: Say) -> None:
    p = rt.ledger.portfolio()
    say(f"Equity ${p.equity:,.0f} | drawdown {p.drawdown_pct:.1%}")
    for x in p.positions:
        say(f"{x.id} {x.ticker}: {x.shares} @ {x.avg_cost:.2f}, last {x.last_price:.2f} ({x.unrealized_pct:+.1%}), stop {x.stop:.2f}, add-ons {x.add_ons}")
    for alert_id, a in rt.ledger.open_alerts():
        say(f"open alert {alert_id}: {a.ticker} {a.action} - {a.reason}")


def demo(settings: Settings, say: Say, full: bool = False) -> None:
    """A full trading cycle on synthetic data, in its own folder."""
    home = settings.var_dir / "demo"
    if home.exists():
        shutil.rmtree(home)
    base = replace(settings, data_source="fixture", embedder="hash", mode="assisted", notifier="console",
                   var_dir=home, as_of=FIXTURE_AS_OF, qdrant_url=None, lancedb_uri=None, market_mcp_url=None, backtest_mcp_url=None)

    only = SHORT_DEMO if base.reasoner == "nemotron" and not full else None
    started = datetime.now(UTC)

    def start(as_of: date = FIXTURE_AS_OF) -> NexusRuntime:
        rt = NexusRuntime(replace(base, as_of=as_of), notifier=Out())
        # The demo's human answers at once, so the approval clock stands still however slow the model is.
        rt.deps.clock = lambda: started
        return rt

    def approve(rt: NexusRuntime, ticker: str) -> None:
        row = rt.ledger.signals("id = ?", (ident(ticker),))[0]
        if row["status"] != "awaiting_approval":
            say(f"approve {ticker}: nothing to approve, the verdict was {row['verdict']}")
            return
        reason = "demo: read the escalation and accepted it" if row["escalations"] else ""
        attempt(f"approve {ticker}" + (" (escalated, so with a written reason)" if reason else ""),
                lambda: rt.decide(ident(ticker), True, reason))

    class Out:
        def send(self, text: str) -> None:
            say(f"{'-' * 88}\n{text}\n{'-' * 88}")

    def attempt(label: str, action: Callable[[], Any]) -> None:
        try:
            say(f"{label}: {action()}")
        except OperatorError as exc:
            say(f"{label}: REFUSED - {exc}")

    def ident(ticker: str) -> str:
        return f"{ticker}-{FIXTURE_AS_OF:%Y%m%d}"

    say("=== 1. Seed the stores (synthetic data, reasoner: " + base.reasoner + ") ===")
    seed(base, say)
    say(f"\n=== 2. Scan on {FIXTURE_AS_OF}: every surviving candidate pauses for a human ===")
    if only:
        say(f"Short demo: {', '.join(sorted(only))}. Expect a few minutes per candidate; add --full for all of them.")
    with start() as rt:
        result = rt.scan(progress=_progress, only=only)
        say("\n--- Scan summary ---")
        print_scan(result, say)
    say("\n=== 3. Human decisions, after a restart (state comes back from the checkpoint) ===")
    with start() as rt:
        approve(rt, "ARVN")
        approve(rt, "FLUX")
        attempt("approve HELX without a reason", lambda: rt.decide(ident("HELX"), True))
        attempt("reject HELX", lambda: rt.decide(ident("HELX"), False, "FDA decision inside the window"))
        (home / "quote_overrides.json").write_text(json.dumps({"KITE": 48.5}), encoding="utf-8")
        attempt("approve KITE after its price has jumped", lambda: rt.decide(ident("KITE"), True, "strong revenue growth"))
        (home / "quote_overrides.json").unlink()
        for ticker in ("ARVN", "FLUX"):
            if rt.ledger.signal(ident(ticker))["status"] != "approved":
                continue
            plan = rt.ledger.signal(ident(ticker))["plan"]
            attempt(f"fill {ticker} with double the shares", lambda plan=plan, t=ticker: rt.record_fill(ident(t), plan["entry"], plan["shares"] * 2))
            p = rt.record_fill(ident(ticker), plan["entry"], plan["shares"])
            say(f"filled {ticker} by hand: {p.shares} @ {p.avg_cost:.2f}, stop {p.stop:.2f}")
    for days in (7, 14):
        day = FIXTURE_AS_OF + timedelta(days=days)
        say(f"\n=== {4 if days == 7 else 5}. Monitor and backfill on {day} ===")
        with start(day) as rt:
            for alert_id, alert in rt.monitor():
                if alert.action == "trim":
                    attempt(f"skip {alert_id} without a reason", lambda a=alert_id: rt.act(a, False))
                attempt(f"act on {alert_id} ({alert.ticker} {alert.action})",
                        lambda a=alert_id: f"position now {(p := rt.act(a, True)).shares} shares, stop {p.stop:.2f}")
            say(f"outcomes backfilled for {rt.backfill()} signals")
            print_portfolio(rt, say)
            if days == 14:
                say("\n=== 6. Shadow-ledger metrics (synthetic outcomes, illustrative only) ===")
                say(json.dumps(compute_metrics(rt.ledger.signals()), indent=2))


def telegram_loop(settings: Settings, rt: NexusRuntime) -> None:
    bot = rt.notifier
    if not isinstance(bot, TelegramNotifier):
        raise SystemExit("set NEXUS_NOTIFIER=telegram first")
    offset = 0
    print("Listening for Telegram commands. Press Ctrl+C to stop.")
    while True:
        try:
            texts, offset = bot.commands(offset)
            for text in texts:
                bot.send(handle_command(rt, text))
        except ConnectionError as exc:
            logging.warning("%s; retrying", exc)
            time.sleep(5)


def handle_command(rt: NexusRuntime, text: str) -> str:
    command, _, rest = text.strip().partition(" ")
    target, _, reason = rest.strip().partition(" ")
    lines: list[str] = []
    try:
        match command.lower():
            case "/approve" | "/reject":
                r = rt.decide(target.upper(), command.lower() == "/approve", reason)
                return f"{r['signal_id']}: {r['status']} - {r['detail']}"
            case "/pending":
                return "\n".join(r["id"] for r in rt.pending()) or "Nothing is waiting for approval."
            case "/portfolio":
                print_portfolio(rt, lines.append)
            case "/scan":
                print_scan(rt.scan(), lines.append)
            case "/monitor":
                return f"{len(rt.monitor())} new lifecycle alerts"
            case "/kill":
                rt.kill_switch.engage(rest or "engaged from Telegram")
                return "Kill switch engaged. All outgoing alerts are paused. Release it from the command line."
            case _:
                return "Commands: /scan /pending /approve ID [reason] /reject ID reason /portfolio /monitor /kill"
    except (OperatorError, LookupError, KillSwitchEngaged, ToolError) as exc:
        return f"Refused: {exc}"
    return "\n".join(lines) or "Nothing to report."


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="nexus", description="Advisory trading research. Never places orders.")
    parser.add_argument("--as-of", type=date.fromisoformat, help="market date to simulate (fixture data)")
    parser.add_argument("--mode", choices=["shadow", "assisted"])
    parser.add_argument("--reasoner", choices=["offline", "claude", "nemotron"])
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("demo", help="run a full cycle on synthetic data")
    p.add_argument("--transcript", type=Path, help="also save the output to this file")
    p.add_argument("--full", action="store_true", help="review every candidate, even with a slow local model")
    p = sub.add_parser("evaluate", help="run the scenario and fault-injection evaluation")
    p.add_argument("--out", type=Path, default=PROJECT_ROOT / "var" / "evaluation")
    sub.add_parser("seed", help="build the pattern and filing stores")
    sub.add_parser("ingest", help="refresh filings only")
    p = sub.add_parser("scan", help="screen the universe and reason about each candidate")
    p.add_argument("--min-adr", type=float, default=0.0)
    p.add_argument("--vcp-only", action="store_true")
    sub.add_parser("pending", help="list signals waiting for a decision")
    for name in ("approve", "reject"):
        p = sub.add_parser(name)
        p.add_argument("signal_id")
        p.add_argument("--reason", default="")
    p = sub.add_parser("fill", help="record an order you placed yourself")
    p.add_argument("signal_id")
    p.add_argument("--price", type=float, required=True)
    p.add_argument("--shares", type=int, required=True)
    p.add_argument("--override", default="", metavar="REASON")
    sub.add_parser("monitor", help="check open positions")
    p = sub.add_parser("act", help="respond to a lifecycle alert")
    p.add_argument("alert_id")
    choice = p.add_mutually_exclusive_group(required=True)
    choice.add_argument("--done", action="store_true")
    choice.add_argument("--skip", action="store_true")
    p.add_argument("--price", type=float)
    p.add_argument("--shares", type=int)
    p.add_argument("--reason", default="")
    sub.add_parser("portfolio")
    sub.add_parser("backfill", help="attach realised outcomes to past signals")
    sub.add_parser("metrics", help="shadow-ledger metrics")
    p = sub.add_parser("trace", help="print the full audit trail of one signal")
    p.add_argument("signal_id")
    p = sub.add_parser("kill", help="engage or release the kill switch")
    p.add_argument("state", choices=["on", "off", "status"])
    p.add_argument("--reason", default="engaged by the operator")
    sub.add_parser("telegram", help="serve Telegram commands")
    p = sub.add_parser("ui", help="open the local web interface")
    p.add_argument("--port", type=int, default=8800)
    p.add_argument("--no-browser", action="store_true")
    return parser


def run(args: argparse.Namespace, settings: Settings) -> int:
    say: Say = lambda text: print(text, flush=True)  # noqa: E731
    match args.command:
        case "demo":
            lines: list[str] = []

            def tee(text: str) -> None:
                lines.append(text)
                say(text)

            demo(settings, tee, args.full)
            if args.transcript:
                args.transcript.parent.mkdir(parents=True, exist_ok=True)
                args.transcript.write_text("\n".join(lines) + "\n", encoding="utf-8")
            return 0
        case "evaluate":
            from nexus.evaluation.suite import evaluate, to_markdown

            report = evaluate(settings, progress=lambda m: print(f"... {m}", file=sys.stderr))
            args.out.mkdir(parents=True, exist_ok=True)
            (args.out / "evaluation_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            (args.out / "evaluation_report.md").write_text(to_markdown(report), encoding="utf-8")
            say(f"Scenarios {report['scenarios_passed']}/{len(report['scenarios'])}, "
                f"faults contained {report['faults_passed']}/{len(report['faults'])}. Report: {args.out}")
            ok = report["scenarios_passed"] == len(report["scenarios"]) and report["faults_passed"] == len(report["faults"])
            return 0 if ok else 1
        case "ui":
            from nexus.ui.server import serve

            return serve(settings, args.port, not args.no_browser)
        case "seed":
            seed(settings, say)
            return 0
        case "ingest":
            say(f"indexed {ingest_filings(settings)} filing chunks")
            return 0
        case "kill":
            switch = KillSwitch(settings.kill_switch_path)
            if args.state == "on":
                switch.engage(args.reason)
            elif args.state == "off":
                switch.release()
            say(f"kill switch: {'ENGAGED - ' + switch.reason if switch.engaged else 'off'}")
            return 0

    if not settings.backtest_mcp_url and not settings.history_path.exists():
        say("No stores found. Run `nexus seed` first.")
        return 2
    with NexusRuntime(settings) as rt:
        match args.command:
            case "scan":
                print_scan(rt.scan(_progress, min_adr_percent=args.min_adr, vcp_flag=args.vcp_only), say)
            case "pending":
                for r in rt.pending():
                    say(f"{r['id']} {r['setup']} {r['verdict']}{' [escalated] ' + '; '.join(r['escalations']) if r['escalations'] else ''}")
            case "approve" | "reject":
                r = rt.decide(args.signal_id.upper(), args.command == "approve", args.reason)
                say(f"{r['signal_id']}: {r['status']} - {r['detail']}")
            case "fill":
                p = rt.record_fill(args.signal_id.upper(), args.price, args.shares, args.override)
                say(f"tracking {p.id}: {p.shares} {p.ticker} @ {p.avg_cost:.2f}, stop {p.stop:.2f}")
            case "monitor":
                alerts = rt.monitor()
                for alert_id, a in alerts:
                    say(f"{alert_id} {a.ticker} {a.action}: {a.reason}")
                say(f"{len(alerts)} new alerts")
            case "act":
                p = rt.act(args.alert_id, args.done, args.reason, args.price, args.shares)
                say(f"{p.ticker}: {p.shares} shares, stop {p.stop:.2f}, {p.status}")
            case "portfolio":
                print_portfolio(rt, say)
            case "backfill":
                say(f"updated {rt.backfill()} signals")
            case "metrics":
                rows = rt.ledger.signals()
                say(json.dumps({"overall": compute_metrics(rows), "by_playbook": by_playbook(rows),
                                "trim_decisions": rt.override_costs()}, indent=2))
            case "trace":
                say(json.dumps(rt.ledger.signal(args.signal_id.upper()), indent=2))
            case "telegram":
                telegram_loop(settings, rt)
    return 0


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    logging.basicConfig(stream=sys.stderr, level=logging.INFO if args.verbose else logging.ERROR, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpx2"):  # request URLs can contain tokens
        logging.getLogger(noisy).setLevel(logging.WARNING)
    try:
        settings = Settings.from_env()
        settings = replace(settings, **{k: v for k in ("as_of", "mode", "reasoner") if (v := getattr(args, k))})
        return run(args, settings)
    except KeyboardInterrupt:
        return 130
    except (OperatorError, LookupError, KillSwitchEngaged, StoreBusy, ToolError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
