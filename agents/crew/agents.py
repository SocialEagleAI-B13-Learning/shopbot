"""ShopBot's Order and Support agents built with CrewAI.

Each customer turn runs a CrewAI Agent (role, goal, backstory = our prompt) with the MCP tools it may use:

    history + new message ──> CrewAI Agent ──(tool calls)──> MCP server ──> Excel / FAQ / graph
                                   │
                                   └─ place_order / cancel_order ──> confirmation card, turn ends
                                                                     (runs only after Confirm)

Same public interface as the LangGraph agents (chat / confirm / pending_confirmation / history / feedback),
so the Manager, FastAPI and the UI don't care which framework is underneath.
"""
from __future__ import annotations

import asyncio
import json
import logging
import uuid
from dataclasses import dataclass, field
from typing import Any

from agents import crew as _crew  # noqa: F401 - sets CrewAI privacy defaults before crewai is imported
from agents import tracing
from agents.base import REPLY_STYLE, AgentReply, default_confirmation, language_note, parse_yes_no
from agents.crew.llm import crew_llm
from agents.crew.run_context import RunContext, start_trace
from agents.crew.tools import ToolFactory, record
from agents.events import EVENT_SINK
from agents.mcp_bridge import MCPToolbox
from agents.order_agent import CONFIRM_TOOLS as ORDER_CONFIRM_TOOLS
from agents.order_agent import ORDER_TOOLS
from agents.order_agent import build_confirmation as order_confirmation
from agents.prompts import order_agent_prompt, support_agent_prompt
from agents.support_agent import SUPPORT_TOOLS

log = logging.getLogger("shopbot.crew")
MAX_HISTORY = 40
MAX_ITER = 10          # tool-call rounds per turn (LangGraph version: recursion limit 25 ≈ 12 rounds)

NOT_CONFIRMED = ("[System note: the customer did NOT confirm, so nothing was done. "
                 "Ask what they would like to change.]")


@dataclass
class CrewSession:
    messages: list[dict] = field(default_factory=list)       # full history incl. tool calls / results
    pending: dict | None = None                               # {"calls": [...], "payload": {...}}


def trim(messages: list[dict], limit: int = MAX_HISTORY) -> list[dict]:
    """Last `limit` messages, starting at a user turn so tool calls stay paired with their results."""
    if len(messages) <= limit:
        return list(messages)
    window = messages[-limit:]
    for i, m in enumerate(window):
        if m.get("role") == "user":
            return window[i:]
    return window


class CrewAgentBase:
    AGENT_NAME = "agent"
    RUN_NAME = "ShopBot Agent"
    LABEL = "agent"                      # progress-event label key (order / support)
    ROLE = "ShopBot assistant"
    GOAL = "Help the customer"
    TOOLS: list[str] = []
    CONFIRM_TOOLS: set[str] = set()
    FRAMEWORK = "crewai"

    def __init__(self, llm: Any = None, toolbox: MCPToolbox | None = None):
        self._model = llm
        self.toolbox = toolbox
        self._own_toolbox = toolbox is None
        self.llm = None
        self.graph = None                # set on start() (the Manager checks it, like the LangGraph agents)
        self.factory: ToolFactory | None = None
        self.sessions: dict[str, CrewSession] = {}

    # -- per-agent hooks
    def system_prompt(self) -> str:
        raise NotImplementedError

    async def build_confirmation(self, toolbox: MCPToolbox, calls: list[dict], session_id: str) -> dict:
        return await default_confirmation(toolbox, calls, session_id)

    # -- lifecycle
    async def start(self) -> "CrewAgentBase":
        if self.toolbox is None:
            self.toolbox = await MCPToolbox().start()
        _crew.quiet_console()
        self.llm = crew_llm("agent", model=self._model)
        self.factory = ToolFactory(self.toolbox, self.TOOLS, self.CONFIRM_TOOLS)
        self.graph = self
        return self

    async def close(self) -> None:
        if self._own_toolbox and self.toolbox:
            await self.toolbox.close()

    async def __aenter__(self) -> "CrewAgentBase":
        return await self.start()

    async def __aexit__(self, *exc: Any) -> None:
        await self.close()

    def session(self, session_id: str) -> CrewSession:
        return self.sessions.setdefault(session_id, CrewSession())

    # -- state
    async def pending_confirmation(self, session_id: str) -> dict | None:
        s = self.sessions.get(session_id)
        return s.pending["payload"] if s and s.pending else None

    async def history(self, session_id: str) -> list[dict]:
        return list(self.session(session_id).messages)

    # -- conversation
    async def chat(self, session_id: str, text: str) -> AgentReply:
        s = self.session(session_id)
        if s.pending:
            answer = parse_yes_no(text)
            if answer is not None:
                return await self.confirm(session_id, answer)
            s.pending = None                                  # a new request = the old one is not confirmed
            return await self._turn(session_id, f"{NOT_CONFIRMED}\n\n{text}", shown=text)
        return await self._turn(session_id, text)

    async def confirm(self, session_id: str, approved: bool) -> AgentReply:
        s = self.session(session_id)
        if not s.pending:
            return AgentReply(text="There is nothing waiting for confirmation.", agent=self.AGENT_NAME)
        pending, s.pending = s.pending, None
        if not approved:
            return await self._turn(session_id, NOT_CONFIRMED, shown="Cancel")
        # The customer tapped Confirm: run exactly the actions shown on the card, then let the agent report back.
        done: list[tuple[str, dict]] = []
        events: list[dict] = []
        for call in pending["calls"]:
            try:
                result = await self.toolbox.call(call["name"], call["args"], session_id=session_id)
            except Exception as exc:  # noqa: BLE001
                result = {"ok": False, "error": "tool_failed", "message": f"{type(exc).__name__}: {exc}"[:300]}
            done.append((call["name"], result))
            events.append({"tool": call["name"], "ok": result.get("ok", True), "error": result.get("error"),
                           "message": result.get("message", "")})
        results = "\n".join(f"{name}: {json.dumps(res, ensure_ascii=False, default=str)}" for name, res in done)
        note = (f"[System note: the customer tapped Confirm. Results:\n{results}\n"
                "Tell the customer the outcome clearly (order ID, total, delivery date, or the problem).]")
        reply = await self._turn(session_id, note, shown="Confirm")
        reply.tools_used = [c["name"] for c in pending["calls"]] + reply.tools_used
        reply.events = events + reply.events
        return reply

    async def _turn(self, session_id: str, task: str, shown: str | None = None) -> AgentReply:
        """One CrewAI Agent run. `task` goes to the model; `shown` is what history records as the customer's
        words (so system notes don't pile up in the conversation)."""
        from app.config import settings
        from crewai import Agent

        s = self.session(session_id)
        run_id = str(uuid.uuid4())
        ctx = RunContext(session_id=session_id, agent=self.LABEL, loop=asyncio.get_running_loop(),
                         sink=EVENT_SINK.get(), confirm_builder=self.build_confirmation, toolbox=self.toolbox)
        ctx.trace = start_trace(run_id, self.RUN_NAME, {"message": shown or task},
                                {"session_id": session_id, "agent": self.AGENT_NAME, "framework": "crewai",
                                 "model": self.llm.model, "reply_style": REPLY_STYLE.get()},
                                [self.AGENT_NAME, settings.app_env, "crewai"])
        agent = Agent(role=self.ROLE, goal=self.GOAL, backstory=self.system_prompt() + language_note(),
                      tools=self.factory.tools(ctx), llm=self.llm.for_run(ctx), max_iter=MAX_ITER,
                      allow_delegation=False, verbose=False)
        history = trim(s.messages)
        request = history + [{"role": "user", "content": task}]
        try:
            out = await agent.akickoff(request)
        except (NotImplementedError, TypeError, AttributeError, KeyError):
            RunContext.end(ctx.trace, error="programming error")
            raise
        except Exception as exc:  # noqa: BLE001 - e.g. OpenAI unreachable, key/credit problem
            log.error("%s failed: %s: %s", self.AGENT_NAME, type(exc).__name__, exc)
            RunContext.end(ctx.trace, error=f"{type(exc).__name__}: {exc}")
            return AgentReply(text="Sorry, I'm having trouble connecting right now. Please try again in a moment - "
                                   "or say 'talk to support' and our team will help you.",
                              run_id=run_id, agent=self.AGENT_NAME, flags=["llm_error"])

        text = (out.raw or "").strip()
        new = [m for m in (out.messages or [])[1 + len(request):] if m.get("role") != "system"]
        s.messages = history + [{"role": "user", "content": shown if shown is not None else task}] + \
            [_clean(m) for m in new]
        common = {"tools_used": list(ctx.tools_used), "events": list(ctx.events), "run_id": run_id,
                  "sources": list(ctx.sources), "agent": self.AGENT_NAME}
        if ctx.pending:
            s.pending = ctx.pending
            reply = AgentReply(text=ctx.pending["payload"]["summary"], confirmation=ctx.pending["payload"], **common)
        else:
            reply = AgentReply(text=text or "Sorry, I couldn't come up with an answer. Please try again.", **common)
        if not new or new[-1].get("role") != "assistant" or (new[-1].get("content") or "") != reply.text:
            s.messages.append({"role": "assistant", "content": reply.text})
        RunContext.end(ctx.trace, {"reply": reply.text, "tools_used": reply.tools_used,
                                   "confirmation": bool(reply.confirmation)})
        return reply

    def feedback(self, reply: AgentReply, good: bool, comment: str | None = None) -> bool:
        return tracing.send_feedback(reply.run_id, 1.0 if good else 0.0, comment)


def _clean(m: dict) -> dict:
    """Keep only what a chat model needs to see again next turn."""
    keep = {k: m[k] for k in ("role", "content", "tool_calls", "tool_call_id", "name") if k in m and m[k] is not None}
    content = keep.get("content")
    if content is None or content == "None":           # assistant tool-call messages have no text
        keep["content"] = ""
    elif not isinstance(content, str):
        keep["content"] = json.dumps(content, ensure_ascii=False, default=str)
    return keep


class CrewOrderAgent(CrewAgentBase):
    AGENT_NAME = "order-agent"
    RUN_NAME = "ShopBot Order Agent (CrewAI)"
    LABEL = "order"
    ROLE = "ShopBot Order Assistant"
    GOAL = ("Help the customer find clothes, build outfits, manage their cart, and place, track, cancel, "
            "return or exchange orders - using only real data from the store tools.")
    TOOLS = ORDER_TOOLS
    CONFIRM_TOOLS = ORDER_CONFIRM_TOOLS

    def system_prompt(self) -> str:
        return order_agent_prompt()

    async def build_confirmation(self, toolbox: MCPToolbox, calls: list[dict], session_id: str) -> dict:
        return await order_confirmation(toolbox, calls, session_id)


class CrewSupportAgent(CrewAgentBase):
    AGENT_NAME = "support-agent"
    RUN_NAME = "ShopBot Support Agent (CrewAI)"
    LABEL = "support"
    ROLE = "ShopBot Customer Support Assistant"
    GOAL = ("Answer store-policy questions from the FAQ with sources, check order and ticket status, and "
            "hand the customer to a human when they ask or when you can't help.")
    TOOLS = SUPPORT_TOOLS
    CONFIRM_TOOLS: set[str] = set()

    def system_prompt(self) -> str:
        return support_agent_prompt()


__all__ = ["CrewAgentBase", "CrewOrderAgent", "CrewSupportAgent", "record"]
