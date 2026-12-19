"""Claude-backed trio: one bounded ReAct loop (Specialist) and three single-shot structured calls."""

from __future__ import annotations

from typing import Any, TypeVar

import anthropic
from pydantic import BaseModel, ValidationError

from nexus.agents.evidence import EvidenceTools
from nexus.agents.prompts import ARBITRATOR, CHALLENGER, REBUTTAL, SHARED, SPECIALIST, context, show
from nexus.agents.trio import RUBRICS, AgentError, Brief
from nexus.config import RULES, Settings
from nexus.mcp_client import ToolError
from nexus.models import Critique, FinalVerdict, Rebuttal, SpecialistDraft

T = TypeVar("T", bound=BaseModel)
MAX_TOKENS = 16_000


class ClaudeTrio:
    name = "claude"

    def __init__(self, settings: Settings, client: anthropic.Anthropic | None = None) -> None:
        self.model, self.effort = settings.model, settings.effort
        self.client = client or anthropic.Anthropic(max_retries=1)

    # --- Plumbing --------------------------------------------------------------------------------
    def _call(self, brief: Brief, schema: type[T], system: str, messages: list[Any], **extra: Any) -> Any:
        timeout = brief.budget.remaining_seconds()
        try:
            response = self.client.with_options(timeout=timeout).beta.messages.parse(
                model=self.model,
                max_tokens=MAX_TOKENS,
                system=system,
                messages=messages,
                output_format=schema,
                # Deliberation stays inside one trajectory (adaptive thinking) instead of a tree.
                thinking={"type": "adaptive"},
                output_config={"effort": self.effort},
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
                **extra,
            )
        except anthropic.AuthenticationError as exc:
            raise AgentError("Claude credentials are missing or invalid") from exc
        except anthropic.RateLimitError as exc:
            raise AgentError("Claude rate limit reached") from exc
        except anthropic.APIStatusError as exc:
            raise AgentError(f"Claude API error {exc.status_code}") from exc
        except anthropic.APIConnectionError as exc:
            raise AgentError("could not reach the Claude API in time") from exc
        except ValidationError as exc:
            raise AgentError(f"{schema.__name__} failed schema validation") from exc
        u = response.usage
        brief.budget.tokens_used += (
            u.input_tokens + u.output_tokens + (u.cache_read_input_tokens or 0) + (u.cache_creation_input_tokens or 0)
        )
        if response.stop_reason in ("refusal", "max_tokens"):
            raise AgentError(f"model stopped early: {response.stop_reason}")
        return response

    @staticmethod
    def _parsed(response: Any, schema: type[T]) -> T:
        if response.parsed_output is None:
            raise AgentError(f"model returned no {schema.__name__}")
        return response.parsed_output

    def _single(self, brief: Brief, schema: type[T], role: str, user: str) -> T:
        response = self._call(brief, schema, f"{SHARED}\n\n{role}", [{"role": "user", "content": user}])
        return self._parsed(response, schema)

    # --- Agents ----------------------------------------------------------------------------------
    def specialist(self, brief: Brief, tools: EvidenceTools) -> SpecialistDraft:
        system = f"{SHARED}\n\n{SPECIALIST.format(rubric=RUBRICS[brief.candidate.playbook])}"
        definitions = [
            {"name": t.name, "description": t.description or t.name, "input_schema": t.input_schema}
            for name, t in sorted(tools.tools.definitions().items())
        ]
        messages: list[Any] = [{"role": "user", "content": context(brief)}]
        for step in range(RULES.max_react_steps + 1):
            final = step == RULES.max_react_steps
            response = self._call(
                brief, SpecialistDraft, system, messages,
                tools=definitions,
                # One tool per step; on the last step tools are switched off so the loop must end.
                tool_choice={"type": "none"} if final else {"type": "auto", "disable_parallel_tool_use": True},
                cache_control={"type": "ephemeral"},
            )
            calls = [b for b in response.content if b.type == "tool_use"]
            if not calls:
                return self._parsed(response, SpecialistDraft)
            messages.append({"role": "assistant", "content": response.content})
            results = []
            for call in calls:
                try:
                    content, failed = tools.run_for_model(call.name, dict(call.input)), False
                except (ToolError, PermissionError, ValidationError) as exc:
                    content, failed = f"Tool call rejected: {exc}", True
                results.append({"type": "tool_result", "tool_use_id": call.id, "content": content, "is_error": failed})
            messages.append({"role": "user", "content": results})
        raise AgentError("step limit reached without a verdict")

    def challenger(self, brief: Brief, draft: SpecialistDraft) -> Critique:
        return self._single(brief, Critique, CHALLENGER.format(rubric=RUBRICS[brief.candidate.playbook]), f"{context(brief)}\n\n{show('Specialist draft', draft)}")

    def rebuttal(self, brief: Brief, draft: SpecialistDraft, critique: Critique) -> Rebuttal:
        return self._single(brief, Rebuttal, REBUTTAL, "\n\n".join(
            [context(brief), show("Your draft", draft), show("Challenger critique", critique)]))

    def arbitrator(
        self, brief: Brief, draft: SpecialistDraft, critique: Critique, rebuttal: Rebuttal | None
    ) -> FinalVerdict:
        parts = [context(brief), show("Specialist draft", draft), show("Challenger critique", critique)]
        if rebuttal:
            parts.append(show("Specialist rebuttal", rebuttal))
        return self._single(brief, FinalVerdict, ARBITRATOR.format(rubric=RUBRICS[brief.candidate.playbook]), "\n\n".join(parts))
