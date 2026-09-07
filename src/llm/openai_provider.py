"""OpenAI-compatible provider.

Covers OpenAI's own models and any endpoint that speaks the OpenAI
chat-completions API -- notably local servers (Ollama, vLLM, LM Studio) and
aggregators (Together, Groq, OpenRouter) via `base_url`. That single class is
therefore the path to most non-Claude models, including self-hosted open weights.

The `openai` package is imported lazily so the project has no hard dependency on
it; you only need it installed if you actually use this provider.
"""

from __future__ import annotations

import json

from llm.base import LLMProvider, RunResult


class OpenAICompatibleProvider(LLMProvider):
    name = "openai"

    def __init__(
        self,
        model: str,
        base_url: str | None = None,
        api_key: str | None = None,
        max_tokens: int = 8000,
        extra: dict | None = None,
    ) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover
            raise SystemExit(
                "The OpenAI-compatible provider needs the 'openai' package: "
                "pip install openai"
            ) from exc

        kwargs = {}
        if base_url:
            kwargs["base_url"] = base_url
        if api_key:
            kwargs["api_key"] = api_key
        self.client = OpenAI(**kwargs)
        self.model = model
        self.max_tokens = max_tokens
        self.extra = extra or {}

    def run(self, *, system, user_message, tools, max_turns=40) -> RunResult:
        schemas = [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                },
            }
            for t in tools
        ]
        tool_map = {t.name: t for t in tools}
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user_message},
        ]

        usage: list[dict] = []
        final_text = ""

        for turn in range(1, max_turns + 1):
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=schemas,
                max_tokens=self.max_tokens,
                **self.extra,
            )
            choice = resp.choices[0]
            msg = choice.message
            u = resp.usage
            usage.append(
                {
                    "turn": turn,
                    "input_tokens": getattr(u, "prompt_tokens", 0) if u else 0,
                    "output_tokens": getattr(u, "completion_tokens", 0) if u else 0,
                    "finish_reason": choice.finish_reason,
                }
            )
            if msg.content:
                final_text = msg.content

            # Append the assistant turn (with any tool_calls) before results.
            messages.append(
                msg.model_dump(exclude_none=True)
                if hasattr(msg, "model_dump")
                else {"role": "assistant", "content": msg.content}
            )

            if not msg.tool_calls:
                break

            for tc in msg.tool_calls:
                try:
                    args = json.loads(tc.function.arguments or "{}")
                    out = tool_map[tc.function.name].run(**args)
                except Exception as exc:
                    out = {"error": f"{type(exc).__name__}: {exc}"}
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json.dumps(out),
                    }
                )

        return RunResult(final_text=final_text, usage=usage)

    def complete(self, *, system: str, user_message: str) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user_message},
            ],
            max_tokens=self.max_tokens,
        )
        return resp.choices[0].message.content or ""
