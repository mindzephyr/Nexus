"""HTTP layer of the local interface. There is no login, so it accepts requests from this machine only."""

from __future__ import annotations

import os
import threading
import webbrowser
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import uvicorn
from pydantic import BaseModel, Field, ValidationError
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.middleware import Middleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from nexus.config import Settings
from nexus.mcp_client import ToolError
from nexus.safety.guards import KillSwitchEngaged
from nexus.ui.engine import Busy, Engine

STATIC = Path(__file__).parent / "static"
HOSTS = ["127.0.0.1", "localhost"]
HEADERS = {
    "Content-Security-Policy": "default-src 'self'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
    "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer", "Cache-Control": "no-store",
}


class RunBody(BaseModel):
    tickers: list[str] = Field(max_length=50)
    reasoner: str
    model: str | None = None


class DecideBody(BaseModel):
    id: str
    approve: bool
    reason: str = Field(default="", max_length=1_000)


class FillBody(BaseModel):
    id: str
    price: float = Field(gt=0, allow_inf_nan=False)
    shares: int = Field(gt=0)
    override: str = Field(default="", max_length=1_000)


class ActBody(BaseModel):
    id: str
    done: bool
    reason: str = Field(default="", max_length=1_000)


class KillBody(BaseModel):
    on: bool
    reason: str = Field(default="", max_length=300)


class Empty(BaseModel):
    pass


def _reply(body: Any, status: int = 200) -> JSONResponse:
    return JSONResponse(body, status, headers=HEADERS)


def build_app(engine: Engine) -> Starlette:
    async def guarded(work: Callable[[], Any]) -> Response:
        try:
            return _reply({"ok": True, "result": await run_in_threadpool(work)})
        except Busy as exc:
            return _reply({"error": str(exc)}, 409)
        except LookupError as exc:
            return _reply({"error": str(exc.args[0]) if exc.args else "not found"}, 404)
        except (ValueError, KillSwitchEngaged, ToolError) as exc:
            return _reply({"error": str(exc)}, 400)

    def post(path: str, model: type[BaseModel], action: Callable[[Any], Any]) -> Route:
        async def endpoint(request: Request) -> Response:
            # Another website open in the same browser must not be able to press these buttons.
            origin = request.headers.get("origin")
            if origin and urlsplit(origin).netloc != request.headers.get("host"):
                return _reply({"error": "cross-site request refused"}, 403)
            if request.headers.get("content-type", "").split(";")[0].strip() != "application/json":
                return _reply({"error": "expected JSON"}, 415)
            try:
                body = model.model_validate_json(await request.body())
            except ValidationError as exc:
                first = exc.errors()[0]
                return _reply({"error": f"{'.'.join(map(str, first['loc'])) or 'request'}: {first['msg']}"}, 400)
            return await guarded(lambda: action(body))

        return Route(path, endpoint, methods=["POST"])

    async def index(_request: Request) -> Response:
        return FileResponse(STATIC / "index.html", headers=HEADERS)

    async def state(_request: Request) -> Response:
        return _reply(await run_in_threadpool(engine.view))

    async def chart(request: Request) -> Response:
        return await guarded(lambda: engine.chart(request.path_params["ticker"]))

    return Starlette(
        routes=[
            Route("/", index), Route("/api/state", state), Route("/api/chart/{ticker}", chart),
            post("/api/run", RunBody, lambda b: engine.analyse(b.tickers, b.reasoner, b.model)),
            post("/api/stop", Empty, lambda _b: engine.stop()),
            post("/api/decide", DecideBody, lambda b: engine.decide(b.id, b.approve, b.reason)),
            post("/api/fill", FillBody, lambda b: engine.fill(b.id, b.price, b.shares, b.override)),
            post("/api/act", ActBody, lambda b: engine.act(b.id, b.done, b.reason)),
            post("/api/advance", Empty, lambda _b: engine.advance()),
            post("/api/reset", Empty, lambda _b: engine.reset()),
            post("/api/kill", KillBody, lambda b: engine.kill(b.on, b.reason)),
            Mount("/static", StaticFiles(directory=STATIC)),
        ],
        middleware=[Middleware(TrustedHostMiddleware, allowed_hosts=HOSTS)],
    )


def serve(settings: Settings, port: int, open_browser: bool) -> int:
    url = f"http://localhost:{port}"
    engine = Engine(settings)
    print(f"Nexus is running at {url}\nPress Ctrl+C in this window to stop it.", flush=True)
    if open_browser:
        threading.Timer(1.0, webbrowser.open, [url]).start()
    try:
        uvicorn.run(build_app(engine), host="127.0.0.1", port=port, log_level="warning")
    finally:
        if not engine.close():
            os._exit(0)  # a model call is still in progress; do not hang for minutes waiting on it
    return 0
