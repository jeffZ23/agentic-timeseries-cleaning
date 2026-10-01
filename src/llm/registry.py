"""Provider factory: turn a name and options into an `LLMProvider`.

Adding a backend means one branch here and one provider module; nothing that
calls the model changes. That keeps the model an experimental variable rather
than a hard-coded dependency.
"""

from __future__ import annotations

from llm.base import LLMProvider

# Used when only a provider is named. Sonnet 5.5 matched Opus 5.5 on the Logan
# River test at half the cost.
DEFAULT_MODELS = {
    "anthropic": "claude-sonnet-5-5",
    "openai": "gpt-4o",
}


def make_provider(
    provider: str,
    model: str | None = None,
    *,
    base_url: str | None = None,
    api_key: str | None = None,
    max_tokens: int = 8000,
    extra: dict | None = None,
) -> LLMProvider:
    """Construct a provider by name: 'anthropic', or 'openai' (which also
    serves local and other OpenAI-compatible endpoints via `base_url`)."""
    provider = provider.lower()
    model = model or DEFAULT_MODELS.get(provider)
    if model is None:
        raise SystemExit(f"unknown provider '{provider}' and no model given")

    if provider == "anthropic":
        from llm.anthropic_provider import AnthropicProvider

        return AnthropicProvider(model=model, max_tokens=max_tokens, api_key=api_key, extra=extra)
    if provider == "openai":
        from llm.openai_provider import OpenAICompatibleProvider

        return OpenAICompatibleProvider(model=model, base_url=base_url, api_key=api_key,
                                        max_tokens=max_tokens, extra=extra)
    raise SystemExit(f"unknown provider '{provider}'. Known: anthropic, openai")
