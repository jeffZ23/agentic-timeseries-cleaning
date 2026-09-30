"""Anthropic (Claude) provider.

A manual tool-calling loop over `client.messages.create`. We use the stable
Messages API (not the beta tool_runner) so the loop is explicit and mirrors the
structure of other providers, which keeps the abstraction honest. Extended
thinking is optional and off by default -- it improves reasoning but costs more
and complicates parity across providers.
"""

from __future__ import annotations

import json

from llm.base import LLMProvider, RunResult, ToolSpec


class AnthropicProvider(LLMProvider):
    name = "anthropic"

    def __init__(
        self,
        model: str,
        max_tokens: int = 8000,
        thinking_budget: int = 0,
        api_key: str | None = None,
        extra: dict | None = None,
    ) -> None:
        import anthropic

        self.model = model
        self.max_tokens = max_tokens
        self.thinking_budget = thinking_budget
        self.extra = extra or {}
        self.client = (
            anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()
        )

    def run(self, *, system, user_message, tools, max_turns=40) -> RunResult:
        schemas = [
            {"name": t.name, "description": t.description, "input_schema": t.parameters}
            for t in tools
        ]
        tool_map = {t.name: t for t in tools}
        messages = [{"role": "user", "content": user_message}]

        params = dict(self.extra)
        if self.thinking_budget > 0:
            params["thinking"] = {"type": "enabled", "budget_tokens": self.thinking_budget}

        usage: list[dict] = []
        final_text = ""

        for turn in range(1, max_turns + 1):
            resp = self.client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                system=system,
                tools=schemas,
                messages=messages,
                **params,
            )
            usage.append(
                {
                    "turn": turn,
                    "input_tokens": resp.usage.input_tokens,
                    "output_tokens": resp.usage.output_tokens,
                    "stop_reason": resp.stop_reason,
                }
            )
            text = "".join(b.text for b in resp.content if b.type == "text")
            if text:
                final_text = text

            # Echo the assistant turn back verbatim (preserves any thinking/
            # tool_use blocks with their signatures), then answer tool calls.
            messages.append({"role": "assistant", "content": resp.content})

            if resp.stop_reason != "tool_use":
                break

            results = []
            for block in resp.content:
                if block.type != "tool_use":
                    continue
                try:
                    out = tool_map[block.name].run(**(block.input or {}))
                except Exception as exc:  # surface tool errors to the model
                    out = {"error": f"{type(exc).__name__}: {exc}"}
                results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": json.dumps(out),
                    }
                )
            messages.append({"role": "user", "content": results})

        return RunResult(final_text=final_text, usage=usage)

    def complete(self, *, system: str, user_message: str) -> str:
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            messages=[{"role": "user", "content": user_message}],
        )
        # Running totals, so an experiment can report what it cost.
        totals = self.__dict__.setdefault(
            "usage_totals", {"calls": 0, "input_tokens": 0, "output_tokens": 0}
        )
        totals["calls"] += 1
        totals["input_tokens"] += resp.usage.input_tokens
        totals["output_tokens"] += resp.usage.output_tokens
        return "".join(b.text for b in resp.content if b.type == "text")
