"""The Manager agent's routing, built with CrewAI.

    ManagerFlow (CrewAI Flow)
        @start   route      -> rules first; the CrewAI router Agent only when the rules aren't sure
        @router  dispatch   -> "order" | "support" | "manager"
        @listen  handle_order / handle_support / handle_manager

CrewRouterClassifier is a CrewAI Agent that answers with a RouteDecision as JSON (validated with pydantic).
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
from contextlib import contextmanager
from typing import Any

from crewai.flow.flow import Flow, listen, router, start
from pydantic import BaseModel, ConfigDict

from agents import crew as _crew  # noqa: F401 - CrewAI privacy defaults
from agents.crew.llm import crew_llm
from agents.crew.run_context import RunContext
from agents.events import EVENT_SINK
from agents.router import ROUTER_PROMPT, RouteDecision, RuleClassifier

log = logging.getLogger("shopbot.crew")


# ----------------------------------------------------------------------------- router agent
class CrewRouterClassifier:
    """CrewAI Agent that classifies intent + language as validated JSON. Falls back to keyword rules on any error."""
    name = "crewai"

    def __init__(self, llm: Any = None, fallback: RuleClassifier | None = None):
        self.fallback = fallback or RuleClassifier()
        self.llm = crew_llm("router", model=llm)

    async def aclassify(self, text: str, active_agent: str | None = None, last_bot: str = "") -> RouteDecision:
        from crewai import Agent
        try:
            ctx = RunContext(session_id="router", agent="manager", loop=asyncio.get_running_loop())
            agent = Agent(role="ShopBot Intent Router",
                          goal="Decide which ShopBot assistant should handle the customer's message, and its language.",
                          backstory=ROUTER_PROMPT.format(active=active_agent or "none",
                                                         last_bot=(last_bot or "none")[:500]),
                          llm=self.llm.for_run(ctx), tools=[], max_iter=2, allow_delegation=False, verbose=False)
            out = await agent.akickoff(f"Customer message: {text}\n\n{JSON_REPLY}")
            decision = parse_decision(out.raw)
            if decision.intent == "follow_up" and not active_agent:
                decision.intent = "unclear"
            return decision
        except Exception as exc:  # noqa: BLE001 - routing must never fail
            log.warning("CrewAI router failed (%s) - using rules", exc)
            return self.fallback.classify(text, active_agent, last_bot)


# Plain JSON (validated with pydantic) works the same on GPT-5.6, Hermes 3 and test models.
JSON_REPLY = ('Reply with ONLY a JSON object, no other text: {"intent": "<' +
              " | ".join(RouteDecision.model_fields["intent"].annotation.__args__) +
              '>", "language": "<en | ta | hi>", "confidence": <0 to 1>, "reason": "<a few words>"}')


def parse_decision(raw: str) -> RouteDecision:
    """The model's JSON (possibly inside ```json fences or extra text) -> RouteDecision."""
    match = re.search(r"\{.*\}", raw or "", re.S)
    if not match:
        raise ValueError(f"no JSON in router output: {raw[:80]!r}")
    return RouteDecision(**json.loads(match.group(0)))


# ----------------------------------------------------------------------------- the flow
class RouteState(BaseModel):
    model_config = ConfigDict(extra="allow")
    session_id: str = ""
    text: str = ""
    route: str = ""
    decision: dict = {}


class ManagerFlow(Flow[RouteState]):
    manager: Any = None              # the ManagerAgent (owns sessions, agents, handoff)
    reply: Any = None
    sink: Any = None                 # live-progress sink of the request (passed in, not via context)

    @start()
    async def route(self) -> None:
        if self.state.route and self.state.decision:             # decided already, alongside moderation
            return
        r, decision = await self.manager.decide(self.state.session_id, self.state.text)
        self.state.route, self.state.decision = r, decision.model_dump()

    @router(route)
    def dispatch(self) -> str:
        return self.state.route

    @listen("order")
    async def handle_order(self) -> None:
        with self._progress():
            self.reply = (await self.manager._node_agent(self._as_dict(), "order"))["reply"]

    @listen("support")
    async def handle_support(self) -> None:
        with self._progress():
            self.reply = (await self.manager._node_agent(self._as_dict(), "support"))["reply"]

    @listen("manager")
    async def handle_manager(self) -> None:
        with self._progress():
            self.reply = (await self.manager._node_manager(self._as_dict()))["reply"]

    @contextmanager
    def _progress(self):
        token = EVENT_SINK.set(self.sink)
        try:
            yield
        finally:
            EVENT_SINK.reset(token)

    def _as_dict(self) -> dict:
        return {"session_id": self.state.session_id, "text": self.state.text, "route": self.state.route,
                "decision": self.state.decision}


class CrewRouteGraph:
    """Drop-in for the Manager's LangGraph graph: ainvoke(state, config) -> {"reply": AgentReply}."""

    def __init__(self, manager: Any):
        self.manager = manager

    async def ainvoke(self, state: dict, config: dict | None = None) -> dict:
        flow = ManagerFlow(manager=self.manager, sink=EVENT_SINK.get())
        await flow.kickoff_async(inputs={"session_id": state["session_id"], "text": state["text"],
                                         "route": state.get("route") or "", "decision": state.get("decision") or {}})
        if flow.reply is None:
            raise RuntimeError(f"ManagerFlow produced no reply (route={flow.state.route!r})")
        return {"reply": flow.reply}
