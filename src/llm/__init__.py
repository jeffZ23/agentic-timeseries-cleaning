"""Model-agnostic access to a language model.

The model is used for one job: reading analysts' answers and writing them up
as rules (review/distill.py). Everything provider-specific lives behind one
small interface, `LLMProvider.complete`, so switching between Claude models,
or to an OpenAI-compatible endpoint, is a setting rather than a code change.
"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent.parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from llm.base import LLMProvider  # noqa: E402
from llm.registry import make_provider  # noqa: E402

__all__ = ["LLMProvider", "make_provider"]
