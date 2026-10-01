"""Anthropic (Claude) provider, over the stable Messages API."""

from __future__ import annotations

from llm.base import LLMProvider


class AnthropicProvider(LLMProvider):
    name = "anthropic"

    def __init__(self, model: str, max_tokens: int = 8000, api_key: str | None = None,
                 extra: dict | None = None) -> None:
        super().__init__()
        import anthropic

        self.model = model
        self.max_tokens = max_tokens
        self.extra = extra or {}
        self.client = anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()

    def complete(self, *, system: str, user_message: str) -> str:
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            messages=[{"role": "user", "content": user_message}],
            **self.extra,
        )
        self._count(resp.usage.input_tokens, resp.usage.output_tokens)
        return "".join(b.text for b in resp.content if b.type == "text")
