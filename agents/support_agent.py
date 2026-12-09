"""Support agent - answers policy questions from the FAQ (RAG) and escalates to a human.

Built on agents/base.py. Every policy answer is grounded in search_faq results; the passages it used
come back in AgentReply.sources so the UI can show them.
"""
from __future__ import annotations

from agents.base import BaseAgent
from agents.prompts import support_agent_prompt

SUPPORT_TOOLS = ["search_faq", "get_store_policies", "create_support_ticket", "get_ticket_status",
                 "get_order_status"]


class SupportAgent(BaseAgent):
    AGENT_NAME = "support-agent"
    RUN_NAME = "ShopBot Support Agent"
    TOOLS = SUPPORT_TOOLS
    CONFIRM_TOOLS: set[str] = set()       # nothing irreversible here: tickets are safe to create

    def system_prompt(self) -> str:
        return support_agent_prompt()
