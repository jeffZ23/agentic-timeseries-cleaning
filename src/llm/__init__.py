"""Model-agnostic agent layer.

The cleaning tools and `CleaningSession` are plain Python and depend on no LLM.
Everything provider-specific lives here, behind one small interface
(`LLMProvider`), so switching from Claude to another model or provider is a
config choice rather than a code change. That also turns "which model?" into a
clean ablation axis for the paper: run the identical toolset under different
models and compare cleaning quality and cost.
"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent.parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from llm.base import LLMProvider, RunResult, ToolSpec  # noqa: E402
from llm.tools_adapter import build_tool_specs  # noqa: E402
from llm.registry import make_provider  # noqa: E402

__all__ = [
    "LLMProvider",
    "RunResult",
    "ToolSpec",
    "build_tool_specs",
    "make_provider",
]
