"""External boundaries, exercised against local fakes: Claude API, HTTP MCP, Telegram, Alpaca, EDGAR."""

import json
import socket
import threading
import time
from datetime import UTC, datetime

import anthropic
import httpx2
import pytest
import uvicorn

from nexus.agents.claude import ClaudeTrio
from nexus.agents.evidence import EvidencePacket, EvidenceTools
from nexus.agents.trio import AgentError, Brief, Budget
from nexus.cli import handle_command
from nexus.config import RULES, Settings
from nexus.data.providers import LiveProvider
from nexus.mcp_client import SPECIALIST_TOOLS, McpConnection, ScopedTools
from nexus.mcp_servers import market_data
from nexus.mcp_servers.transport import auth_options
from nexus.notify import TelegramNotifier
from tests.test_core import candidate

DRAFT = {"verdict": "keep", "rationale": "Guidance was raised",
         "citations": [{"evidence_id": "E2", "quote": "raised its full-year guidance"}]}


def reply(content, stop="end_turn"):
    return httpx2.Response(200, json={
        "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5", "content": content,
        "stop_reason": stop, "stop_sequence": None, "usage": {"input_tokens": 100, "output_tokens": 50}})


def tool_use(name="search_news", **args):
    return [{"type": "thinking", "thinking": "", "signature": "sig"}, {"type": "tool_use", "id": "toolu_1", "name": name, "input": args}]


@pytest.fixture
def claude(runtime):
    rt = runtime()

    def make(responses):
        requests = []

        def handler(request):
            requests.append(json.loads(request.content))
            return responses(len(requests)) if callable(responses) else responses[len(requests) - 1]

        client = anthropic.Anthropic(api_key="test", max_retries=0, http_client=httpx2.Client(transport=httpx2.MockTransport(handler)))
        packet = EvidencePacket()
        packet.add("deterministic_core", "FLUX", "FLUX shows an MB setup.")
        brief = Brief(candidate("FLUX"), packet, Budget(deadline=time.time() + 60))
        tools = EvidenceTools(rt.deps.research, packet, brief.candidate, rt.settings.market_now())
        return ClaudeTrio(Settings(), client), brief, tools, requests

    return make


def test_claude_react_loop(claude):
    trio, brief, tools, requests = claude([reply(tool_use(ticker="FLUX", not_before="2026-11-01T00:00:00+00:00"), "tool_use"),
                                           reply([{"type": "text", "text": json.dumps(DRAFT)}])])
    assert trio.specialist(brief, tools).verdict == "keep"
    first, second = requests
    assert {t["name"] for t in first["tools"]} == SPECIALIST_TOOLS
    assert first["thinking"] == {"type": "adaptive"} and first["output_config"]["effort"] == "medium"
    assert first["output_config"]["format"]["type"] == "json_schema"
    assert first["tool_choice"] == {"type": "auto", "disable_parallel_tool_use": True}
    assert second["messages"][:1] == first["messages"], "history is append-only"
    assert second["messages"][1]["content"][0]["signature"] == "sig", "thinking blocks are replayed unchanged"
    result = second["messages"][2]["content"][0]
    assert result["tool_use_id"] == "toolu_1" and "untrusted_evidence" in result["content"]
    assert "raised its full-year guidance" in brief.packet.items[1].text
    assert brief.budget.tokens_used == 300


def test_claude_step_limit_is_hard(claude):
    trio, brief, tools, requests = claude(lambda _n: reply(tool_use(ticker="FLUX", not_before=""), "tool_use"))
    with pytest.raises(AgentError, match="step limit"):
        trio.specialist(brief, tools)
    assert len(requests) == RULES.max_react_steps + 1 and requests[-1]["tool_choice"] == {"type": "none"}


def test_claude_is_told_when_a_tool_call_is_refused(claude):
    trio, brief, tools, requests = claude([reply(tool_use(ticker="TSLA"), "tool_use"), reply([{"type": "text", "text": json.dumps(DRAFT)}])])
    trio.specialist(brief, tools)
    assert requests[1]["messages"][2]["content"][0]["is_error"] is True


@pytest.mark.parametrize("bad", [
    lambda: reply([], "refusal"),
    lambda: reply([{"type": "text", "text": '{"verdict": "keep"'}], "max_tokens"),
    lambda: reply([{"type": "text", "text": json.dumps({**DRAFT, "shares": 500})}]),
    lambda: httpx2.Response(401, json={"type": "error", "error": {"type": "authentication_error", "message": "x"}}),
    lambda: httpx2.Response(529, json={"type": "error", "error": {"type": "overloaded_error", "message": "x"}}),
])
def test_claude_failures_become_agent_errors(claude, bad):
    trio, brief, tools, _ = claude(lambda _n: bad())
    with pytest.raises(AgentError):
        trio.specialist(brief, tools)


def test_streamable_http_requires_the_bearer_token(settings):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    token, url = "t" * 32, f"http://127.0.0.1:{port}"
    app = market_data.build_server(settings, **auth_options(token, url)).streamable_http_app()
    server = uvicorn.Server(uvicorn.Config(app, port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        while not server.started:
            time.sleep(0.05)
        for headers in ({}, {"Authorization": "Bearer wrong"}):
            assert httpx2.post(f"{url}/mcp", json={}, headers=headers).status_code == 401
        connection = McpConnection(url=f"{url}/mcp", token=token)
        try:
            assert ScopedTools(connection, SPECIALIST_TOOLS).call("get_quote", ticker="FLUX")["price"] > 0
        finally:
            connection.close()
    finally:
        server.should_exit = True
        thread.join(10)


def test_telegram_ignores_strangers_and_never_leaks_the_token():
    def handler(request):
        if request.url.path.endswith("getUpdates"):
            return httpx2.Response(200, json={"ok": True, "result": [
                {"update_id": 7, "message": {"chat": {"id": 42}, "text": "/pending"}},
                {"update_id": 8, "message": {"chat": {"id": 666}, "text": "/approve FLUX-1"}}]})
        raise httpx2.ConnectError(f"cannot reach {request.url}")

    bot = TelegramNotifier("SECRET", "42", httpx2.Client(transport=httpx2.MockTransport(handler)))
    assert bot.commands(0) == (["/pending"], 9)
    with pytest.raises(ConnectionError) as err:
        bot.send("hello")
    assert "SECRET" not in str(err.value) and err.value.__cause__ is None


def test_chat_commands(runtime):
    rt = runtime()
    assert "FLUX" in handle_command(rt, "/scan")
    assert "FLUX" in handle_command(rt, "/pending")
    signal = next(r["id"] for r in rt.pending() if r["ticker"] == "FLUX")
    assert "Refused" in handle_command(rt, f"/reject {signal}")
    assert "approved" in handle_command(rt, f"/approve {signal.lower()}")
    assert "Commands" in handle_command(rt, "buy 100 shares")
    handle_command(rt, "/kill drill")
    assert "Refused" in handle_command(rt, "/scan")


def test_live_provider_parsing():
    def handler(request):
        path = request.url.path
        if path.endswith("/bars"):
            second = request.url.params.get("page_token")
            bar = {"t": "2026-11-20T05:00:00Z" if second else "2026-11-19T05:00:00Z", "o": 1, "h": 2, "l": 1, "c": 2, "v": 10}
            return httpx2.Response(200, json={"bars": [bar], "next_page_token": None if second else "p2"})
        if path.endswith("company_tickers.json"):
            return httpx2.Response(200, json={"0": {"cik_str": 123, "ticker": "ABC"}})
        if "submissions" in path:
            today = datetime.now(UTC).date().isoformat()
            return httpx2.Response(200, json={"filings": {"recent": {
                "form": ["4", "8-K", "10-K"], "filingDate": [today, today, "2001-01-01"],
                "accessionNumber": ["0-1", "0-2", "0-3"], "primaryDocument": ["a.htm", "b.htm", "c.htm"]}}})
        return httpx2.Response(200, text="<style>x{}</style><p>Risk&nbsp;Factors</p><div>We sell <b>widgets</b></div>")

    settings = Settings(data_source="live", alpaca_key_id="k", alpaca_secret_key="s", sec_user_agent="nexus test")
    live = LiveProvider(settings, httpx2.Client(transport=httpx2.MockTransport(handler)))
    assert [b["date"] for b in live.bars("ABC")] == ["2026-11-19", "2026-11-20"]
    filings = live.filings("ABC")
    assert [f["doc_type"] for f in filings] == ["8-K"] and filings[0]["text"] == "Risk Factors\nWe sell widgets"
    assert live.filings("ZZZ") == [] and live.events("ABC", datetime.now(UTC).date()) is None
