from __future__ import annotations

from dataclasses import replace

import pytest

from nexus.agents.offline import OfflineTrio
from nexus.config import Settings
from nexus.evaluation.suite import Silent, clone_stores
from nexus.mcp_client import McpConnection
from nexus.mcp_servers import backtest, market_data
from nexus.runtime import NexusRuntime, ingest_filings, ingest_patterns


@pytest.fixture(scope="session")
def seeded(tmp_path_factory) -> Settings:
    settings = Settings(mode="assisted", var_dir=tmp_path_factory.mktemp("nexus") / "seed")
    ingest_patterns(settings)
    ingest_filings(settings)
    return settings


@pytest.fixture
def settings(seeded, tmp_path) -> Settings:
    return replace(seeded, var_dir=clone_stores(seeded, tmp_path / "var"))


@pytest.fixture
def runtime(settings):
    """Factory for runtimes with in-process MCP servers. The servers outlive a 'restart'."""
    opened, servers = [], []

    def make(trio=None, **changes) -> NexusRuntime:
        s = replace(settings, **changes)
        while opened:  # one process at a time, as with the embedded stores in production
            opened.pop().__exit__()
        if not servers:
            servers.extend([market_data.build_server(s), backtest.build_server(s)])
        rt = NexusRuntime(s, trio=trio or OfflineTrio(), notifier=Silent(),
                          market=McpConnection(servers[0]), backtest=McpConnection(servers[1]))
        opened.append(rt)
        return rt

    yield make
    for rt in opened:
        rt.__exit__()
