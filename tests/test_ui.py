"""The local web interface, end to end over HTTP with the offline reasoner."""

import time

import pytest
from starlette.testclient import TestClient

from nexus.config import Settings
from nexus.ui.engine import Engine
from nexus.ui.server import build_app


def settle(client):
    for _ in range(600):
        state = client.get("/api/state").json()
        if state["ready"] and not state["job"]:
            return state
        time.sleep(0.1)
    raise AssertionError("the interface never became idle")


@pytest.fixture
def ui(tmp_path):
    engine = Engine(Settings(var_dir=tmp_path))
    client = TestClient(build_app(engine), base_url="http://localhost:8800")
    settle(client)
    yield client, engine
    settle(client)
    engine.close()


def test_full_journey(ui):
    client, engine = ui

    def post(path, **body):
        return client.post(f"/api/{path}", json=body)

    assert post("run", tickers=[], reasoner="offline").status_code == 400
    assert post("run", tickers=["FLUX"], reasoner="nemotron", model="some-other-model").status_code == 400
    assert post("run", tickers=["FLUX", "HELX", "CYGN", "LUMP"], reasoner="offline").status_code == 200
    assert post("decide", id="FLUX-20261120", approve=True).status_code == 409, "no decisions during an analysis"
    state = settle(client)
    by = {s["ticker"]: s for s in state["signals"]}
    assert {t: s["verdict"] for t, s in by.items()} == {"FLUX": "keep", "HELX": "downgrade", "CYGN": "veto"}
    assert "trend gate" in next(u for u in state["universe"] if u["ticker"] == "LUMP")["screened_out"]
    assert set(state["seconds_left"]) == {by["FLUX"]["id"], by["HELX"]["id"]}
    assert len(state["outbox"]) == 2 and "features" not in by["FLUX"]["trace"]["candidate"]

    refused = post("decide", id=by["HELX"]["id"], approve=True)
    assert refused.status_code == 400 and "written reason" in refused.json()["error"]
    assert post("decide", id=by["FLUX"]["id"], approve=True).json()["result"]["status"] == "approved"
    plan = by["FLUX"]["plan"]
    assert "policy exception" in post("fill", id=by["FLUX"]["id"], price=plan["entry"], shares=plan["shares"] * 2).json()["error"]
    assert post("fill", id=by["FLUX"]["id"], price=plan["entry"], shares=plan["shares"]).status_code == 200
    assert settle(client)["portfolio"]["positions"][0]["ticker"] == "FLUX"

    assert post("advance").status_code == 200
    assert post("advance").json()["result"]["alerts"] >= 1
    assert post("advance").status_code == 400, "the sample data ends after two weeks"
    state = settle(client)
    assert not state["can_advance"] and not state["can_analyse"]
    alert = state["alerts"][0]["id"]
    assert post("act", id=alert, done=False).status_code == 400, "skipping needs a reason"
    assert post("act", id=alert, done=True).status_code == 200

    session = engine.settings.var_dir
    assert post("reset").status_code == 200
    state = settle(client)
    assert state["signals"] == [] and state["can_analyse"]
    assert session.exists() and session != engine.settings.var_dir


def test_slow_analysis_does_not_use_up_the_approval_window(ui):
    _client, engine = ui
    engine._paused_at = time.time() - 3_600
    during = engine.clock()
    engine.state["paused_seconds"] += 3_600
    engine._paused_at = None
    assert abs((engine.clock() - during).total_seconds()) < 2


def test_kill_switch_blocks_analysis(ui):
    client, _engine = ui
    assert client.post("/api/kill", json={"on": True, "reason": "test"}).status_code == 200
    client.post("/api/run", json={"tickers": ["FLUX"], "reasoner": "offline"})
    state = settle(client)
    assert state["kill"]["on"] and "kill switch" in state["error"] and state["signals"] == []


def test_other_sites_and_hosts_are_refused(ui):
    client, _engine = ui
    body = {"on": True}
    assert client.post("/api/kill", json=body, headers={"Origin": "https://evil.example"}).status_code == 403
    assert client.post("/api/kill", content='{"on": true}', headers={"Content-Type": "text/plain"}).status_code == 415
    assert client.get("/api/state", headers={"Host": "evil.example"}).status_code == 400
    assert client.post("/api/kill", json=body, headers={"Origin": "http://localhost:8800"}).status_code == 200
    page = client.get("/")
    assert page.status_code == 200 and "default-src 'self'" in page.headers["content-security-policy"]
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/api/chart/NOPE").status_code == 404
