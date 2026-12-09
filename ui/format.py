"""Text helpers for the UI."""
from __future__ import annotations


def md(text: str) -> str:
    """Keep the agent's line breaks (Markdown would otherwise join single lines into one paragraph)."""
    return str(text).replace("\r\n", "\n").replace("\n", "  \n")
