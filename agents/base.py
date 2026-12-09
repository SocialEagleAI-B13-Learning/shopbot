"""Shared agent core used by every ShopBot agent (Order, Support, and the Manager in Step 6).

Graph (same for all agents):
            ┌──────────── tool results ────────────┐
            v                                      │
  START -> agent ──(tool calls?)──> gate ──────> tools (MCP)
            │                        │
            │ (plain answer)         └─ a CONFIRM tool? -> PAUSE (interrupt) until the human decides
            v
           END

Each agent only defines: its name, its tools, which tools need confirmation, and its prompt.
"""
from __future__ import annotations

import json
from contextvars import ContextVar
import logging
import re
import unicodedata
import uuid
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import Command, interrupt

from agents import tracing
from agents.events import progress_callbacks
from agents.mcp_bridge import MCPToolbox

log = logging.getLogger("shopbot.agents")
MAX_HISTORY = 40
RECURSION_LIMIT = 25

# --------------------------------------------------------------------------- reply language
# Set by the Manager for each turn: en / ta / hi / ta-Latn (Tanglish) / hi-Latn (Hinglish). None = let the model decide.
REPLY_STYLE: ContextVar[str | None] = ContextVar("reply_style", default=None)


def language_note() -> str:
    from app.i18n import STYLE_INSTRUCTION
    style = REPLY_STYLE.get()
    return f"\n\n# Reply language for this message\n{STYLE_INSTRUCTION[style]}" if style in STYLE_INSTRUCTION else ""


# --------------------------------------------------------------------------- yes / no in 3 languages
YES = {"yes", "y", "yeah", "yep", "yup", "ok", "okay", "k", "sure", "confirm", "confirmed", "go ahead",
       "place it", "place order", "place the order", "do it", "proceed", "haan", "han", "haa", "ha", "ji",
       "haanji", "theek hai", "thik hai", "aamaa", "aama", "amam", "sari", "seri", "ok da", "podu",
       "ஆம்", "ஆமா", "சரி", "ஓகே", "ஆமாம்", "हाँ", "हां", "हा", "जी", "ठीक है", "हाँ जी", "कर दो"}
NO = {"no", "n", "nope", "nah", "cancel", "dont", "don't", "do not", "stop", "wait", "not now", "hold on",
      "nahi", "nahin", "na", "mat", "mat karo", "illa", "illai", "venda", "vendam", "வேண்டாம்", "இல்லை",
      "வேணாம்", "नहीं", "ना", "रुको", "मत करो", "नही"}


def parse_yes_no(text: str) -> bool | None:
    """True for a clear yes, False for a clear no, None if the message is something else."""
    t = unicodedata.normalize("NFC", text).strip().lower()
    t = re.sub(r"[!.,?।]+", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    if not t or len(t.split()) > 4:
        return None
    if t in NO:
        return False
    if t in YES:
        return True
    first = t.split()[0]
    if first in NO:
        return False
    if first in YES and not any(w in NO for w in t.split()):
        return True
    return None


# --------------------------------------------------------------------------- reply object
@dataclass
class AgentReply:
    text: str
    confirmation: dict | None = None          # set when waiting for Confirm / Cancel
    tools_used: list[str] = field(default_factory=list)
    events: list[dict] = field(default_factory=list)   # [{tool, ok, error, message}]
    run_id: str | None = None                  # LangSmith trace id (for feedback)
    sources: list[str] = field(default_factory=list)   # FAQ passages the answer is based on
    agent: str = ""                            # which agent answered
    intent: str = ""                           # set by the Manager: what it decided the customer wanted
    language: str = ""                         # en / ta / hi
    options: list[dict] = field(default_factory=list)  # quick-reply buttons [{label, value}]
    flags: list[str] = field(default_factory=list)     # guardrail events for this turn
    handoff: dict | None = None                        # live human-chat state, when one is active

    @property
    def needs_confirmation(self) -> bool:
        return self.confirmation is not None


def trim_history(messages: list[BaseMessage], limit: int = MAX_HISTORY) -> list[BaseMessage]:
    """Keep the last `limit` messages, starting at a human turn so tool calls stay paired."""
    if len(messages) <= limit:
        return messages
    window = messages[-limit:]
    for i, m in enumerate(window):
        if isinstance(m, HumanMessage):
            return window[i:]
    return window


ConfirmationBuilder = Callable[[MCPToolbox, list[dict], str], Awaitable[dict]]


async def default_confirmation(toolbox: MCPToolbox, calls: list[dict], session_id: str) -> dict:
    lines = [f"{tc['name']}({', '.join(f'{k}={v}' for k, v in tc['args'].items())})" for tc in calls]
    return {"type": "confirm", "actions": [{"tool": tc["name"], "title": f"Run {tc['name']}?", "items": [],
                                            "total": None, "details": []} for tc in calls],
            "summary": "Please confirm:\n" + "\n".join(f"  • {l}" for l in lines)}


# --------------------------------------------------------------------------- graph
def build_agent_graph(llm: BaseChatModel, tools: list[BaseTool], toolbox: MCPToolbox,
                      system_prompt: Callable[[], str], confirm_tools: set[str] | frozenset = frozenset(),
                      confirmation_builder: ConfirmationBuilder = default_confirmation,
                      checkpointer: Any | None = None):
    from agents.llm import with_tools
    llm_with_tools = with_tools(llm, tools)

    async def agent(state: MessagesState, config) -> dict:
        messages = [SystemMessage(system_prompt())] + trim_history(state["messages"])
        response = await llm_with_tools.ainvoke(messages, config)
        return {"messages": [response]}

    def after_agent(state: MessagesState) -> str:
        last = state["messages"][-1]
        return "gate" if isinstance(last, AIMessage) and last.tool_calls else END

    async def gate(state: MessagesState, config) -> Command:
        last: AIMessage = state["messages"][-1]
        risky = [tc for tc in last.tool_calls if tc["name"] in confirm_tools]
        if not risky:
            return Command(goto="tools")
        session_id = config["configurable"]["session_id"]
        payload = await confirmation_builder(toolbox, risky, session_id)
        decision = interrupt(payload)                       # <-- graph pauses here
        approved = decision.get("approved") if isinstance(decision, dict) else bool(decision)
        if approved:
            return Command(goto="tools")
        declined = [ToolMessage(
            content=json.dumps({"ok": False, "error": "not_confirmed",
                                "message": "The customer did NOT confirm, so nothing was done. "
                                           "Ask what they would like to change."}),
            tool_call_id=tc["id"], name=tc["name"]) for tc in last.tool_calls]
        return Command(goto="agent", update={"messages": declined})

    g = StateGraph(MessagesState)
    g.add_node("agent", agent)
    g.add_node("gate", gate, destinations=("tools", "agent"))
    g.add_node("tools", ToolNode(tools))
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", after_agent, {"gate": "gate", END: END})
    g.add_edge("tools", "agent")
    return g.compile(checkpointer=checkpointer or InMemorySaver())


# --------------------------------------------------------------------------- friendly wrapper
class BaseAgent:
    """chat(session_id, text) / confirm(session_id, approved) - what FastAPI and the CLI use."""

    AGENT_NAME = "agent"
    RUN_NAME = "ShopBot Agent"
    TOOLS: list[str] = []
    CONFIRM_TOOLS: set[str] = set()

    def __init__(self, llm: BaseChatModel | None = None, toolbox: MCPToolbox | None = None,
                 checkpointer: Any | None = None):
        self._llm = llm
        self.toolbox = toolbox
        self._own_toolbox = toolbox is None
        self.checkpointer = checkpointer or InMemorySaver()
        self.graph = None

    # -- per-agent hooks
    def system_prompt(self) -> str:
        raise NotImplementedError

    async def build_confirmation(self, toolbox: MCPToolbox, calls: list[dict], session_id: str) -> dict:
        return await default_confirmation(toolbox, calls, session_id)

    # -- lifecycle
    async def start(self):
        if self.toolbox is None:
            self.toolbox = await MCPToolbox().start()
        if self._llm is None:
            from agents.llm import get_llm
            self._llm = get_llm("agent")
        self.graph = build_agent_graph(self._llm, self.toolbox.tools(self.TOOLS), self.toolbox,
                                       lambda: self.system_prompt() + language_note(),
                                       self.CONFIRM_TOOLS, self.build_confirmation, self.checkpointer)
        return self

    async def close(self) -> None:
        if self._own_toolbox and self.toolbox:
            await self.toolbox.close()

    async def __aenter__(self):
        return await self.start()

    async def __aexit__(self, *exc: Any) -> None:
        await self.close()

    # -- config
    def _config(self, session_id: str, run_id: str | None = None) -> dict:
        config: dict[str, Any] = {
            "configurable": {"thread_id": f"{self.AGENT_NAME}:{session_id}", "session_id": session_id},
            "recursion_limit": RECURSION_LIMIT,
        }
        if run_id:                                   # only for real turns, not state lookups
            from app.config import settings
            config.update({
                "run_id": run_id,
                "run_name": self.RUN_NAME,
                "tags": [self.AGENT_NAME, settings.app_env],
                "metadata": {"session_id": session_id, "agent": self.AGENT_NAME,
                             "model": getattr(self._llm, "model_name", type(self._llm).__name__)},
                "callbacks": tracing.callbacks() + progress_callbacks(self.AGENT_NAME),
            })
        return config

    # -- state
    async def pending_confirmation(self, session_id: str) -> dict | None:
        state = await self.graph.aget_state(self._config(session_id))
        for intr in getattr(state, "interrupts", ()) or ():
            return intr.value
        return None

    async def history(self, session_id: str) -> list[BaseMessage]:
        state = await self.graph.aget_state(self._config(session_id))
        return list(state.values.get("messages", [])) if state and state.values else []

    # -- conversation
    async def chat(self, session_id: str, text: str) -> AgentReply:
        if await self.pending_confirmation(session_id):
            answer = parse_yes_no(text)
            if answer is not None:
                return await self.confirm(session_id, answer)
            await self._run(Command(resume={"approved": False}), session_id)   # new request = not confirmed
        return await self._run({"messages": [HumanMessage(text)]}, session_id)

    async def confirm(self, session_id: str, approved: bool) -> AgentReply:
        if not await self.pending_confirmation(session_id):
            return AgentReply(text="There is nothing waiting for confirmation.", agent=self.AGENT_NAME)
        return await self._run(Command(resume={"approved": approved}), session_id)

    async def _run(self, graph_input: Any, session_id: str) -> AgentReply:
        run_id = str(uuid.uuid4())
        config = self._config(session_id, run_id)
        before = len(await self.history(session_id))
        try:
            await self.graph.ainvoke(graph_input, config)
        except GraphRecursionError:
            return AgentReply(text="Sorry, I got stuck on that request. Could you rephrase it, or say "
                                   "'talk to support' and I'll connect you with our team?",
                              run_id=run_id, agent=self.AGENT_NAME)
        except (NotImplementedError, TypeError, AttributeError, KeyError):
            raise                                    # programming errors must fail loudly, not look like an outage
        except Exception as exc:  # noqa: BLE001 - e.g. OpenAI unreachable, key/credit problem
            log.error("%s failed: %s: %s", self.AGENT_NAME, type(exc).__name__, exc)
            return AgentReply(text="Sorry, I'm having trouble connecting right now. Please try again in a moment - "
                                   "or say 'talk to support' and our team will help you.",
                              run_id=run_id, agent=self.AGENT_NAME, flags=["llm_error"])
        new = (await self.history(session_id))[before:]
        tools_used, events, sources = [], [], []
        for m in new:
            if isinstance(m, AIMessage):
                tools_used += [tc["name"] for tc in m.tool_calls]
            if isinstance(m, ToolMessage):
                try:
                    data = json.loads(m.content) if isinstance(m.content, str) else {}
                except json.JSONDecodeError:
                    data = {}
                events.append({"tool": m.name, "ok": data.get("ok", True), "error": data.get("error"),
                               "message": data.get("message", "")})
                sources += [s for s in data.get("sources", []) if s not in sources]
        pending = await self.pending_confirmation(session_id)
        texts = [m.text for m in new if isinstance(m, AIMessage) and m.text.strip()]
        common = {"tools_used": tools_used, "events": events, "run_id": run_id, "sources": sources,
                  "agent": self.AGENT_NAME}
        if pending:
            lead = texts[-1] + "\n\n" if texts else ""
            return AgentReply(text=lead + pending["summary"], confirmation=pending, **common)
        return AgentReply(text=texts[-1] if texts else "Sorry, I couldn't come up with an answer. Please try again.",
                          **common)

    def feedback(self, reply: AgentReply, good: bool, comment: str | None = None) -> bool:
        """Thumbs up / down for a reply -> LangSmith feedback on that exact trace."""
        return tracing.send_feedback(reply.run_id, 1.0 if good else 0.0, comment)
