"""Provider factory: turn a name + options into an `LLMProvider`.

Adding a new backend means adding one branch here and one provider module; the
agent and tools never change. This is the seam that makes the model an
experimental variable rather than a hard-coded dependency.
"""

from __future__ import annotations

from llm.base import LLMProvider

# Convenience defaults so `--provider X` alone picks a sensible model.
DEFAULT_MODELS = {
    "anthropic": "claude-opus-4-8",
    "openai": "gpt-4o",
}


def make_provider(
    provider: str,
    model: str | None = None,
    *,
    base_url: str | None = None,
    api_key: str | None = None,
    max_tokens: int = 8000,
    thinking_budget: int = 0,
    extra: dict | None = None,
) -> LLMProvider:
    """Construct a provider by name.

    Args:
        provider: 'anthropic' or 'openai' (the latter also serves local /
            OpenAI-compatible endpoints via base_url).
        model: model id; falls back to a per-provider default.
        base_url: OpenAI-compatible endpoint (e.g. a local vLLM/Ollama server).
        api_key: explicit key; otherwise the provider reads its env var.
        thinking_budget: Anthropic only -- tokens of extended thinking (0 = off).
    """
    provider = provider.lower()
    model = model or DEFAULT_MODELS.get(provider)
    if model is None:
        raise SystemExit(f"unknown provider '{provider}' and no model given")

    if provider == "anthropic":
        from llm.anthropic_provider import AnthropicProvider

        return AnthropicProvider(
            model=model,
            max_tokens=max_tokens,
            thinking_budget=thinking_budget,
            api_key=api_key,
            extra=extra,
        )
    if provider == "openai":
        from llm.openai_provider import OpenAICompatibleProvider

        return OpenAICompatibleProvider(
            model=model,
            base_url=base_url,
            api_key=api_key,
            max_tokens=max_tokens,
            extra=extra,
        )

    raise SystemExit(
        f"unknown provider '{provider}'. Known: anthropic, openai "
        "(openai covers local/OpenAI-compatible endpoints via --base-url)."
    )
