"""Host-side MCP: one client per server, per-node tool allowlists, validated responses."""

from __future__ import annotations

import json
import logging
import sys
from contextlib import ExitStack, asynccontextmanager
from typing import Any

import httpx2
from anyio.from_thread import start_blocking_portal
from mcp import Client, StdioServerParameters
from mcp.client.streamable_http import streamable_http_client

from nexus.config import PROJECT_ROOT, Settings

log = logging.getLogger("nexus.mcp")


class ToolError(RuntimeError):
    pass


class ToolNotAllowed(PermissionError):
    pass


@asynccontextmanager
async def _telemetry_client(target: Any):
    async def on_log(params: Any) -> None:
        log.info("mcp %s: %s", params.level, params.data)

    async with Client(target, logging_callback=on_log, log_level="info", read_timeout_seconds=60) as client:
        yield client


@asynccontextmanager
async def _http_client(url: str, token: str | None):
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    async with (
        httpx2.AsyncClient(headers=headers, timeout=60) as http,
        _telemetry_client(streamable_http_client(url, http_client=http)) as client,
    ):
        yield client


class McpConnection:
    """A synchronous facade over one MCP client, which lives on its own event-loop thread."""

    def __init__(self, target: Any = None, *, url: str | None = None, token: str | None = None) -> None:
        with ExitStack() as stack:
            self._portal = stack.enter_context(start_blocking_portal())
            session = _http_client(url, token) if url else _telemetry_client(target)
            self._client: Client = stack.enter_context(self._portal.wrap_async_context_manager(session))
            self.tools = {t.name: t for t in self._portal.call(self._client.list_tools).tools}
            self._stack = stack.pop_all()

    def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        result = self._portal.call(self._client.call_tool, name, arguments)
        text = "\n".join(c.text for c in result.content if c.type == "text")
        if result.is_error:
            raise ToolError(f"{name}: {text}")
        payload = result.structured_content if result.structured_content is not None else json.loads(text)
        if not isinstance(payload, dict):
            raise ToolError(f"{name}: expected an object")
        return payload

    def close(self) -> None:
        self._stack.close()


class ScopedTools:
    """The only handle a node gets. Anything outside its allowlist is refused in code."""

    def __init__(self, connection: McpConnection, allowed: frozenset[str]) -> None:
        missing = allowed - connection.tools.keys()
        if missing:
            raise ToolError(f"MCP server does not expose {sorted(missing)}")
        self._connection, self.allowed = connection, allowed

    def call(self, name: str, **arguments: Any) -> dict[str, Any]:
        if name not in self.allowed:
            raise ToolNotAllowed(f"tool {name!r} is not available to this node")
        return self._connection.call(name, arguments)

    def definitions(self) -> dict[str, Any]:
        """MCP tool definitions, filtered to the allowlist: a model never sees any other tool."""
        return {name: self._connection.tools[name] for name in self.allowed}


SCANNER_TOOLS = frozenset({"screen_candidates", "get_ohlcv", "get_quote"})
BACKTEST_TOOLS = frozenset({"run_backtest", "find_analogs"})
SPECIALIST_TOOLS = frozenset({"search_news", "get_filing", "get_earnings_calendar", "get_quote"})
APPROVAL_TOOLS = frozenset({"get_quote"})
MONITOR_TOOLS = frozenset({"get_ohlcv", "get_quote", "get_filing"})


def connect(settings: Settings, module: str, url: str | None) -> McpConnection:
    """Remote Streamable HTTP when a URL is configured, otherwise a local stdio subprocess."""
    if url:
        return McpConnection(url=url, token=settings.mcp_token)
    return McpConnection(StdioServerParameters(
        command=sys.executable, args=["-m", f"nexus.mcp_servers.{module}"],
        env=settings.server_env(), cwd=str(PROJECT_ROOT),
    ))
