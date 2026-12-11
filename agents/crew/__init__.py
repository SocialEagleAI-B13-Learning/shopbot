"""CrewAI implementation of ShopBot's agents (the default; AGENT_FRAMEWORK=langgraph switches back).

    Manager  -> CrewAI Flow (route -> order / support / manager) + a CrewAI router Agent for unclear messages
    Order    -> CrewAI Agent with the 21 order tools from the MCP server
    Support  -> CrewAI Agent with the 5 support tools from the MCP server

Same MCP tools, prompts, confirmation step, guardrails, handoff and API as the LangGraph version.
"""
from __future__ import annotations

import os

# Privacy + offline: no CrewAI telemetry or cloud tracing unless the user turns it on in .env
for _key, _value in {"CREWAI_DISABLE_TELEMETRY": "true", "CREWAI_TRACING_ENABLED": "false"}.items():
    os.environ.setdefault(_key, _value)


def quiet_console() -> None:
    """CrewAI prints big status panels for every run; ShopBot logs instead."""
    try:
        from crewai.events.event_listener import event_listener
        event_listener.formatter.verbose = False
        event_listener.formatter.print = lambda *args, **kwargs: None      # Flow panels ignore verbose
    except Exception:  # noqa: BLE001 - cosmetic only
        pass
