"""The provider-agnostic contract.

A `ToolSpec` describes one callable tool in a neutral form (name, description,
JSON-Schema parameters, and a Python callable that runs it and returns a summary
dict). Every provider converts these into its own tool-calling format.

An `LLMProvider` runs the agentic loop: given a system prompt, a user message,
and the tools, it drives the model to call tools until it stops, and returns the
final text plus per-turn token usage. The provenance of *which* tools ran (and
what they did) is captured independently on the `CleaningSession`, so it is the
same regardless of provider.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable


@dataclass
class ToolSpec:
    """One tool, described in a provider-neutral way."""

    name: str
    description: str
    parameters: dict  # JSON Schema object: {"type":"object","properties":{...}}
    run: Callable[..., dict]  # executes the tool, returns a JSON-able summary


@dataclass
class RunResult:
    """Outcome of one agent run (provenance lives on the session)."""

    final_text: str
    usage: list[dict] = field(default_factory=list)

    @property
    def total_input_tokens(self) -> int:
        return sum(u.get("input_tokens", 0) for u in self.usage)

    @property
    def total_output_tokens(self) -> int:
        return sum(u.get("output_tokens", 0) for u in self.usage)

    @property
    def n_turns(self) -> int:
        return len(self.usage)


class LLMProvider:
    """Base class. Implementations drive one model's tool-calling loop."""

    name = "base"

    def run(
        self,
        *,
        system: str,
        user_message: str,
        tools: list[ToolSpec],
        max_turns: int = 40,
    ) -> RunResult:
        raise NotImplementedError

    def complete(self, *, system: str, user_message: str) -> str:
        """One-shot text completion, no tools.

        Used by triage and distillation, which are structured generation tasks
        rather than agentic loops: the model is asked to explain evidence it has
        been handed, not to go gather more.
        """
        raise NotImplementedError
