"""Nemotron trio, served locally by Ollama. Same prompts, roles and bounds as the Claude trio.

A small local model needs more help to stay inside the rules, and gets it through the output schema,
not through looser checks. The schema lists the verbatim passages that exist in the evidence packet, so
the model selects a quote instead of retyping it. The citation audit still runs on the result.
"""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Any, TypeVar

import httpx2
from pydantic import BaseModel, ValidationError

from nexus.agents.evidence import EvidencePacket, EvidenceTools
from nexus.agents.prompts import ARBITRATOR, CHALLENGER, REBUTTAL, SHARED, SPECIALIST, context, show
from nexus.agents.trio import RUBRICS, AgentError, Brief
from nexus.config import RULES, Settings
from nexus.mcp_client import ToolError
from nexus.models import Critique, FinalVerdict, Rebuttal, SpecialistDraft
from nexus.safety.guards import MIN_QUOTE_CHARS

T = TypeVar("T", bound=BaseModel)
log = logging.getLogger("nexus.nemotron")

MAX_OUTPUT_TOKENS = 3_000
MAX_PASSAGES_PER_ITEM = 40
CHARS_PER_TOKEN = 3  # deliberately low, so the context check errs on the safe side

_GATHER = """\
Call one tool now if the rubric still needs something the evidence does not show. If the rubric is
answered, reply with the single word DONE. Do not repeat a call you have already made."""
_ANSWER = "Give your answer now as JSON. Keep the prose to at most three short sentences and write no digits in it."


def passages(text: str) -> list[str]:
    """Sentences of an evidence item, each an exact substring of it."""
    parts = (p.strip() for line in text.splitlines() for p in re.split(r"(?<=[.!?])\s+", line))
    return [p for p in parts if len(p) >= MIN_QUOTE_CHARS][:MAX_PASSAGES_PER_ITEM]


def answer_schema(model: type[BaseModel], packet: EvidencePacket) -> dict[str, Any]:
    """The model's JSON schema with citations narrowed to passages that really exist. Evidence
    flagged as a possible prompt injection cannot be cited."""
    schema = model.model_json_schema()
    options = [
        {
            "type": "object",
            "properties": {"evidence_id": {"type": "string", "enum": [item.id]}, "quote": {"type": "string", "enum": quotes}},
            "required": ["evidence_id", "quote"],
            "additionalProperties": False,
        }
        for item in packet.items
        if not item.injection_flags and (quotes := passages(item.text))
    ]
    schema["$defs"]["Citation"] = {"anyOf": options}
    properties = schema["properties"]
    if "citations" in properties:
        properties["citations"] |= {"minItems": 1, "maxItems": 3}
    if "objections" in properties:
        properties["objections"]["maxItems"] = 3
    if "confidence" in properties:
        properties["confidence"] = {"type": "number", "enum": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]}
    return schema


class NemotronTrio:
    def __init__(self, settings: Settings, client: httpx2.Client | None = None) -> None:
        self.model, self.num_ctx, self.think = settings.ollama_model, settings.ollama_num_ctx, settings.ollama_think
        self.name = f"ollama:{self.model}"
        self.url = f"{settings.ollama_url.rstrip('/')}/api/chat"
        self.http = client or httpx2.Client()

    def check(self) -> None:
        """Fail once, clearly, before a scan. Otherwise a stopped server would veto every candidate."""
        try:
            response = self.http.get(self.url.replace("/api/chat", "/api/tags"), timeout=10)
            response.raise_for_status()
            installed = {m["name"] for m in response.json()["models"]}
        except (httpx2.HTTPError, ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"Ollama is not answering at {self.url}. Start the Ollama app and try again.") from exc
        if self.model not in installed and f"{self.model}:latest" not in installed:
            raise ValueError(f"{self.model} is not installed in Ollama. Run: ollama pull {self.model}")

    # --- Plumbing --------------------------------------------------------------------------------
    def _chat(self, brief: Brief, messages: list[dict[str, Any]], **extra: Any) -> dict[str, Any]:
        timeout = brief.budget.remaining_seconds()
        # Ollama silently drops the oldest text when a prompt is too long. Losing evidence unnoticed is
        # worse than losing the trade, so refuse instead.
        size = len(json.dumps([messages, extra.get("tools")], ensure_ascii=False)) // CHARS_PER_TOKEN
        if size > self.num_ctx - MAX_OUTPUT_TOKENS:
            raise AgentError(f"prompt of roughly {size} tokens does not fit NEXUS_OLLAMA_NUM_CTX={self.num_ctx}")
        started = time.monotonic()
        try:
            response = self.http.post(self.url, timeout=timeout, json={
                "model": self.model, "messages": messages, "stream": False, "think": self.think, "keep_alive": "30m",
                "options": {"temperature": 0, "seed": 7, "num_ctx": self.num_ctx, "num_predict": MAX_OUTPUT_TOKENS},
                **extra,
            })
        except httpx2.TimeoutException as exc:
            raise AgentError("Nemotron did not answer within the latency budget") from exc
        except httpx2.HTTPError as exc:
            raise AgentError(f"could not reach Ollama at {self.url}; is it running?") from exc
        if response.status_code != 200:
            raise AgentError(f"Ollama returned HTTP {response.status_code}: {response.text[:200]}")
        try:
            body = response.json()
            message = body["message"]
        except (ValueError, KeyError, TypeError) as exc:
            raise AgentError("Ollama returned an unexpected response") from exc
        read, written = body.get("prompt_eval_count") or 0, body.get("eval_count") or 0
        brief.budget.tokens_used += read + written
        log.info("%s: %d tokens read, %d written in %.0fs", brief.candidate.ticker, read, written, time.monotonic() - started)
        if body.get("done_reason") == "length":
            raise AgentError("Nemotron hit its output limit before finishing")
        return message

    def _answer(self, brief: Brief, schema: type[T], messages: list[dict[str, Any]]) -> T:
        message = self._chat(brief, messages, format=answer_schema(schema, brief.packet))
        try:
            return schema.model_validate_json(message.get("content") or "")
        except ValidationError as exc:
            raise AgentError(f"{schema.__name__} failed schema validation") from exc

    def _single(self, brief: Brief, schema: type[T], role: str, parts: list[str]) -> T:
        return self._answer(brief, schema, [
            {"role": "system", "content": f"{SHARED}\n\n{role}"},
            {"role": "user", "content": "\n\n".join([context(brief), *parts, _ANSWER])},
        ])

    # --- Agents ----------------------------------------------------------------------------------
    def specialist(self, brief: Brief, tools: EvidenceTools) -> SpecialistDraft:
        definitions = [
            {"type": "function", "function": {"name": t.name, "description": t.description or t.name, "parameters": t.input_schema}}
            for _, t in sorted(tools.tools.definitions().items())
        ]
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": f"{SHARED}\n\n{SPECIALIST.format(rubric=RUBRICS[brief.candidate.playbook])}"},
            {"role": "user", "content": f"{context(brief)}\n\n{_GATHER}"},
        ]
        made: set[str] = set()
        for _ in range(RULES.max_react_steps):
            message = self._chat(brief, messages, tools=definitions)
            calls = message.get("tool_calls") or []
            if not calls:
                break
            function = calls[0].get("function") or {}  # one tool per step, as in the Claude loop
            name, arguments = str(function.get("name")), function.get("arguments")
            arguments = arguments if isinstance(arguments, dict) else {}
            key = json.dumps([name, arguments], sort_keys=True, default=str)
            if key in made:
                break  # going in circles: move on to the verdict with what is known
            made.add(key)
            try:
                content = tools.run_for_model(name, arguments)
            except (ToolError, PermissionError, ValidationError) as exc:
                content = f"Tool call rejected: {exc}"
            messages += [{**message, "tool_calls": calls[:1]}, {"role": "tool", "tool_name": name, "content": content}]
        # Tools and a forced output format are never combined in one request.
        messages.append({"role": "user", "content": _ANSWER})
        return self._answer(brief, SpecialistDraft, messages)

    def challenger(self, brief: Brief, draft: SpecialistDraft) -> Critique:
        return self._single(brief, Critique, CHALLENGER.format(rubric=RUBRICS[brief.candidate.playbook]), [show("Specialist draft", draft)])

    def rebuttal(self, brief: Brief, draft: SpecialistDraft, critique: Critique) -> Rebuttal:
        return self._single(brief, Rebuttal, REBUTTAL, [show("Your draft", draft), show("Challenger critique", critique)])

    def arbitrator(
        self, brief: Brief, draft: SpecialistDraft, critique: Critique, rebuttal: Rebuttal | None
    ) -> FinalVerdict:
        parts = [show("Specialist draft", draft), show("Challenger critique", critique)]
        if rebuttal:
            parts.append(show("Specialist rebuttal", rebuttal))
        return self._single(brief, FinalVerdict, ARBITRATOR.format(rubric=RUBRICS[brief.candidate.playbook]), parts)
