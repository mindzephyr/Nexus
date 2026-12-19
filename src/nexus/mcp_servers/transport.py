"""Shared entry point: stdio for local subprocesses, bearer-protected Streamable HTTP for hosting."""

from __future__ import annotations

import argparse
import hmac
import logging
import os
import sys
import warnings
from collections.abc import Callable
from typing import Any

import uvicorn
from mcp import MCPDeprecationWarning
from mcp.server import MCPServer
from mcp.server.auth.provider import AccessToken
from mcp.server.auth.settings import AuthSettings

from nexus.config import Settings

SCOPE = "nexus:read"


class StaticTokenVerifier:
    """Constant-time check of one pre-shared token. Put a real authorization server in front of a
    multi-user deployment."""

    def __init__(self, token: str) -> None:
        self._token = token.encode()

    async def verify_token(self, token: str) -> AccessToken | None:
        if not hmac.compare_digest(token.encode(), self._token):
            return None
        return AccessToken(token=token, client_id="nexus-host", scopes=[SCOPE])


def auth_options(token: str, url: str) -> dict[str, Any]:
    return {
        "token_verifier": StaticTokenVerifier(token),
        "auth": AuthSettings(
            issuer_url=url, resource_server_url=url, required_scopes=[SCOPE],
            # The static token exists for this server only, so there is no audience to compare.
            validate_token_resource=False,
        ),
    }


def serve(build: Callable[..., MCPServer], default_port: int) -> None:
    logging.basicConfig(stream=sys.stderr, level=logging.WARNING)
    # notifications/message is what the architecture specifies. MCP has deprecated it but still carries it.
    warnings.filterwarnings("ignore", category=MCPDeprecationWarning)
    parser = argparse.ArgumentParser()
    parser.add_argument("--transport", choices=["stdio", "streamable-http"], default="stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=default_port)
    args = parser.parse_args()
    settings = Settings.from_env()
    if args.transport == "stdio":
        build(settings).run("stdio")
        return
    token = os.environ.get("NEXUS_MCP_TOKEN", "")
    if len(token) < 24:
        raise SystemExit("streamable-http needs NEXUS_MCP_TOKEN with at least 24 characters")
    server = build(settings, **auth_options(token, f"http://{args.host}:{args.port}"))
    uvicorn.run(server.streamable_http_app(host=args.host), host=args.host, port=args.port, log_level="warning")
