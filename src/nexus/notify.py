"""Briefings and delivery channels. Messages are plain text, so retrieved content cannot inject markup."""

from __future__ import annotations

import sys
from datetime import datetime
from typing import Protocol

import httpx2

from nexus.config import Settings
from nexus.models import EdgeReport, FinalVerdict, LifecycleAlert, TradePlan


def entry_briefing(
    signal_id: str, plan: TradePlan, final: FinalVerdict, edge: EdgeReport, escalations: list[str], expires: datetime
) -> str:
    order = (f"BUY STOP {plan.shares} shares on a move through {plan.entry:.2f} (now {plan.reference_price:.2f})"
             if plan.entry > plan.reference_price else f"BUY {plan.shares} shares near {plan.entry:.2f}")
    lines = [
        f"{'[ESCALATED REVIEW]' if escalations else '[ROUTINE BRIEFING]'} {signal_id}",
        f"{plan.ticker} | {plan.setup} ({plan.playbook}) | {plan.sector}",
        f"{order} | stop {plan.stop:.2f} ({plan.stop_basis})",
        f"Notional ${plan.notional:,.0f} | at risk ${plan.risk_dollars:,.0f} | heat after {plan.heat_after_pct:.1%} | sector after {plan.sector_after_pct:.1%}",
        f"Edge: {edge.analog_count} analogs, {edge.analog_win_rate:.0%} winners, {edge.analog_expectancy_5d:+.1%} over 5 days | "
        f"backtest {edge.backtest_win_rate:.0%} wins, payoff {edge.backtest_payoff_ratio}",
        f"Verdict: {final.verdict.upper()} (confidence {final.confidence:.2f}) - {final.rationale}",
        *(f"  [{c.evidence_id}] \"{c.quote}\"" for c in final.citations),
        *(f"Note: {n}" for n in plan.notes),
    ]
    if escalations:
        lines += ["Why this needs your judgment:", *(f"  ! {r}" for r in escalations),
                  "Approving an escalated signal requires a written reason."]
    lines.append(f"Expires {expires:%Y-%m-%d %H:%M:%S} UTC | approve {signal_id} | reject {signal_id}")
    lines.append("Advisory only. Nexus never places orders.")
    return "\n".join(lines)


def lifecycle_briefing(alert_id: str, a: LifecycleAlert, expires: datetime | None) -> str:
    shares = f"{a.shares} shares " if a.shares else ""
    lines = [
        f"{'[ESCALATED REVIEW]' if a.escalated else '[LIFECYCLE ALERT]'} {alert_id}",
        f"{a.ticker}: {a.action.replace('_', ' ').upper()} {shares}near {a.price:.2f}",
        f"Why: {a.reason}",
    ]
    if a.new_stop:
        lines.append(f"Raise stop to {a.new_stop:.2f}")
    if expires:
        lines.append(f"Expires {expires:%Y-%m-%d %H:%M:%S} UTC")
    return "\n".join(lines)


class Notifier(Protocol):
    def send(self, text: str) -> None: ...


class ConsoleNotifier:
    def send(self, text: str) -> None:
        bar = "-" * 88
        print(f"{bar}\n{text}\n{bar}", file=sys.stdout, flush=True)


class TelegramNotifier:
    def __init__(self, token: str, chat_id: str, client: httpx2.Client | None = None) -> None:
        self._base, self.chat_id = f"https://api.telegram.org/bot{token}", chat_id
        self._http = client or httpx2.Client(timeout=40)

    def _api(self, method: str, **body: object) -> dict:
        try:
            response = self._http.post(f"{self._base}/{method}", json=body)
        except httpx2.HTTPError as exc:
            # The URL contains the bot token, so never let the original message escape into a log.
            raise ConnectionError(f"Telegram {method} failed: {type(exc).__name__}") from None
        if response.status_code != 200:
            raise ConnectionError(f"Telegram {method} failed with HTTP {response.status_code}")
        return response.json()

    def send(self, text: str) -> None:
        self._api("sendMessage", chat_id=self.chat_id, text=text[:4096])

    def commands(self, offset: int, wait_seconds: int = 25) -> tuple[list[str], int]:
        """New messages from the configured chat only; everyone else is ignored."""
        updates = self._api("getUpdates", offset=offset, timeout=wait_seconds)["result"]
        texts = []
        for update in updates:
            offset = max(offset, update["update_id"] + 1)
            message = update.get("message") or {}
            if str(message.get("chat", {}).get("id")) == self.chat_id and message.get("text"):
                texts.append(message["text"])
        return texts, offset


class DiscordNotifier:
    def __init__(self, webhook_url: str, client: httpx2.Client | None = None) -> None:
        self._url, self._http = webhook_url, client or httpx2.Client(timeout=20)

    def send(self, text: str) -> None:
        try:
            response = self._http.post(self._url, json={"content": text[:2000], "allowed_mentions": {"parse": []}})
        except httpx2.HTTPError as exc:
            raise ConnectionError(f"Discord webhook failed: {type(exc).__name__}") from None
        if response.status_code >= 300:
            raise ConnectionError(f"Discord webhook failed with HTTP {response.status_code}")


def make_notifier(settings: Settings) -> Notifier:
    if settings.notifier == "telegram":
        if not (settings.telegram_bot_token and settings.telegram_chat_id):
            raise ValueError("telegram needs TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID")
        return TelegramNotifier(settings.telegram_bot_token, settings.telegram_chat_id)
    if settings.notifier == "discord":
        if not settings.discord_webhook_url:
            raise ValueError("discord needs DISCORD_WEBHOOK_URL")
        return DiscordNotifier(settings.discord_webhook_url)
    return ConsoleNotifier()
