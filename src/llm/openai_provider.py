"""OpenAI-compatible provider.

Covers OpenAI's own models and any endpoint that speaks the OpenAI
chat-completions API -- notably local servers (Ollama, vLLM, LM Studio), which
is the path to self-hosted models an agency may require. The `openai` package is
imported lazily, so it is only needed if this provider is used.
"""

from __future__ import annotations

from llm.base import LLMProvider


class OpenAICompatibleProvider(LLMProvider):
    name = "openai"

    def __init__(self, model: str, base_url: str | None = None, api_key: str | None = None,
                 max_tokens: int = 8000, extra: dict | None = None) -> None:
        super().__init__()
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover
            raise SystemExit(
                "The OpenAI-compatible provider needs the 'openai' package: pip install openai"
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

    def complete(self, *, system: str, user_message: str) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user_message},
            ],
            max_tokens=self.max_tokens,
            **self.extra,
        )
        usage = getattr(resp, "usage", None)
        if usage is not None:
            self._count(usage.prompt_tokens, usage.completion_tokens)
        return resp.choices[0].message.content or ""
