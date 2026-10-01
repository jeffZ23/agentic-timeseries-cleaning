"""The provider-agnostic contract.

An `LLMProvider` answers one system prompt plus one user message with text.
That is all rule-writing needs: the model is handed the evidence and the
analysts' answers, and asked to write them up -- it does not go and fetch
anything itself. Providers keep running token totals in `usage_totals`, so an
experiment can report what it cost.
"""

from __future__ import annotations


class LLMProvider:
    """Base class: one-shot text completion."""

    name = "base"

    def __init__(self) -> None:
        self.usage_totals = {"calls": 0, "input_tokens": 0, "output_tokens": 0}

    def complete(self, *, system: str, user_message: str) -> str:
        raise NotImplementedError

    def _count(self, input_tokens: int, output_tokens: int) -> None:
        self.usage_totals["calls"] += 1
        self.usage_totals["input_tokens"] += int(input_tokens or 0)
        self.usage_totals["output_tokens"] += int(output_tokens or 0)
