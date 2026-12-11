"""Manager agent - the front door. Every customer message comes here first.

               ┌────────── order ──────────► Order agent   (shop, cart, place/track/cancel/return)
  message ─► route ─────── support ────────► Support agent (FAQ answers with sources, escalation)
               └────────── manager ────────► greeting / menu / off-topic reply (in en / ta / hi)

How `route` decides (first match wins):
  1. an agent is waiting for Confirm/Cancel and the message is yes/no  -> that agent
  2. a menu choice ("1", "new order", "existing order", "question")    -> menu answer
  3. a confident keyword rule (order ID, "talk to a person", greeting) -> rules (free, instant)
  4. otherwise the LLM router (GPT-5.6 Luna) with the recent conversation; falls back to rules
  5. a follow-up ("size L", an address) stays with the agent already helping
  6. still unclear -> ask "new order, existing order, or a question?"
"""
from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass, field
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from agents import tracing
from agents.base import REPLY_STYLE, AgentReply, BaseAgent, parse_yes_no
from agents.events import AGENT_LABELS, emit
from agents.handoff import TICKET_RE, Handoff, ht, wants_bot, within_support_hours
from agents.mcp_bridge import MCPToolbox
from agents.order_agent import OrderAgent
from app.i18n import reply_style
from agents.router import (GREETING, INTENT_TO_AGENT, LLMClassifier, RouteDecision, RuleClassifier, detect_language,
                           menu_choice)
from agents.support_agent import SupportAgent
from app.config import rules

# =============================================================================== canned replies
TEXT = {
    "en": {
        "greeting": "Hello! 👋 Welcome to {store} - your fashion shopping assistant.",
        "nothing_pending": "There is nothing waiting for confirmation.",
        "menu": "I can help you with:\n1️⃣ Place a new order\n2️⃣ Check an existing order (track, cancel, return)\n"
                "3️⃣ Ask a question or get help\nWhat would you like to do?",
        "unclear": "Sorry, I didn't quite get that.",
        "off_topic": "I'm {store}'s shopping assistant, so I can only help with shopping, orders and our policies.",
        "new_order": "Great! What are you looking for today? For example: \"black t-shirt size L\", "
                     "\"kurti under ₹1500\" or \"outfit for a wedding\".",
        "existing_order": "Sure! Please share your order ID (like SB10001) and the email or phone number used for the order.",
        "faq": "Of course - ask me anything about shipping, returns, payments, refunds, sizes or our policies.",
        "offer_human": "I couldn't find an answer to that. Would you like me to connect you with our support team?",
        "opt_new": "🛍️ New order", "opt_existing": "📦 Existing order", "opt_faq": "❓ Ask a question",
        "opt_human": "🙋 Talk to support",
    },
    "ta": {
        "greeting": "வணக்கம்! 👋 {store}-க்கு வரவேற்கிறோம் - உங்கள் ஃபேஷன் ஷாப்பிங் உதவியாளர்.",
        "nothing_pending": "உறுதிப்படுத்த எதுவும் காத்திருக்கவில்லை.",
        "menu": "நான் உதவக்கூடியவை:\n1️⃣ புதிய ஆர்டர்\n2️⃣ ஏற்கனவே உள்ள ஆர்டர் (டிராக், கேன்சல், ரிட்டர்ன்)\n"
                "3️⃣ கேள்வி / உதவி\nஎன்ன செய்ய விரும்புகிறீர்கள்?",
        "unclear": "மன்னிக்கவும், எனக்கு சரியாகப் புரியவில்லை.",
        "off_topic": "நான் {store}-இன் ஷாப்பிங் உதவியாளர் - ஷாப்பிங், ஆர்டர்கள் மற்றும் எங்கள் பாலிசிகளில் மட்டுமே உதவ முடியும்.",
        "new_order": "சூப்பர்! இன்று என்ன தேடுகிறீர்கள்? உதாரணம்: \"கருப்பு டி-ஷர்ட் சைஸ் L\", \"₹1500-க்குள் குர்தி\".",
        "existing_order": "சரி! உங்கள் ஆர்டர் ID (உதா: SB10001) மற்றும் ஆர்டருக்கு பயன்படுத்திய email அல்லது phone number-ஐ பகிருங்கள்.",
        "faq": "நிச்சயமாக - டெலிவரி, ரிட்டர்ன், பேமெண்ட், ரீஃபண்ட், சைஸ் பற்றி எதுவும் கேளுங்கள்.",
        "offer_human": "இதற்கான பதில் என்னிடம் இல்லை. எங்கள் சப்போர்ட் குழுவுடன் இணைக்கட்டுமா?",
        "opt_new": "🛍️ புதிய ஆர்டர்", "opt_existing": "📦 என் ஆர்டர்", "opt_faq": "❓ கேள்வி", "opt_human": "🙋 சப்போர்ட்",
    },
    "hi": {
        "greeting": "नमस्ते! 👋 {store} में आपका स्वागत है - आपका फैशन शॉपिंग असिस्टेंट।",
        "nothing_pending": "पुष्टि के लिए कुछ भी बाकी नहीं है।",
        "menu": "मैं इनमें मदद कर सकता हूँ:\n1️⃣ नया ऑर्डर\n2️⃣ पुराना ऑर्डर (ट्रैक, कैंसल, रिटर्न)\n"
                "3️⃣ सवाल या मदद\nआप क्या करना चाहेंगे?",
        "unclear": "माफ़ कीजिए, मैं ठीक से समझ नहीं पाया।",
        "off_topic": "मैं {store} का शॉपिंग असिस्टेंट हूँ - सिर्फ़ शॉपिंग, ऑर्डर और हमारी पॉलिसी में मदद कर सकता हूँ।",
        "new_order": "बढ़िया! आज आप क्या ढूँढ रहे हैं? जैसे: \"काली टी-शर्ट साइज़ L\", \"₹1500 तक की कुर्ती\"।",
        "existing_order": "ज़रूर! अपना ऑर्डर ID (जैसे SB10001) और ऑर्डर में दिया गया email या phone number बताइए।",
        "faq": "ज़रूर - डिलीवरी, रिटर्न, पेमेंट, रिफंड, साइज़ या हमारी पॉलिसी के बारे में कुछ भी पूछिए।",
        "offer_human": "मुझे इसका जवाब नहीं मिला। क्या मैं आपको हमारी सपोर्ट टीम से जोड़ दूँ?",
        "opt_new": "🛍️ नया ऑर्डर", "opt_existing": "📦 मेरा ऑर्डर", "opt_faq": "❓ सवाल", "opt_human": "🙋 सपोर्ट",
    },
}


def t(lang: str, key: str) -> str:
    return TEXT.get(lang, TEXT["en"])[key].format(store=rules["store"]["name"])


def menu_options(lang: str) -> list[dict]:
    return [{"label": t(lang, "opt_new"), "value": "1"}, {"label": t(lang, "opt_existing"), "value": "2"},
            {"label": t(lang, "opt_faq"), "value": "3"}]


# =============================================================================== session memory
@dataclass
class Session:
    active: str | None = None                   # "order" / "support" / None
    language: str = "en"
    transcript: list[tuple[str, str]] = field(default_factory=list)   # (speaker, text)
    last_agent: str | None = None               # agent that produced the previous reply
    failed_faq: int = 0                         # support answers in a row without an FAQ match
    handoff: Handoff | None = None              # live chat with a human, when escalated
    preferred: str | None = None                # language the customer picked (en/ta/hi); None = auto-detect

    def last_bot(self) -> str:
        return next((txt for who, txt in reversed(self.transcript) if who == "ShopBot"), "")

    def context(self, n: int = 6) -> str:
        return "\n".join(f"{who}: {txt[:300]}" for who, txt in self.transcript[-n:])


class ManagerState(TypedDict, total=False):
    session_id: str
    text: str
    route: str              # order / support / manager
    decision: dict
    reply: AgentReply


# =============================================================================== manager
class ManagerAgent:
    AGENT_NAME = "manager"
    RUN_NAME = "ShopBot Manager"
    STRONG = 0.9            # rules at or above this confidence skip the LLM router

    def __init__(self, llm=None, router_llm=None, toolbox: MCPToolbox | None = None, classifier=None,
                 order_agent: BaseAgent | None = None, support_agent: BaseAgent | None = None,
                 guardrails=None, notifier=None, framework: str | None = None):
        self._llm, self._router_llm = llm, router_llm
        self.toolbox = toolbox
        self._own_toolbox = toolbox is None
        self.classifier = classifier
        self.rules = RuleClassifier()
        self.agents: dict[str, BaseAgent | None] = {"order": order_agent, "support": support_agent}
        self.sessions: dict[str, Session] = {}
        self.graph = None
        self.guardrails = guardrails
        self.notifier = notifier
        self._background: set[asyncio.Task] = set()
        self.framework = framework or self._framework_from(order_agent, support_agent)

    @staticmethod
    def _framework_from(order_agent: Any, support_agent: Any) -> str:
        """Agents passed in decide the framework; otherwise AGENT_FRAMEWORK in .env (default crewai)."""
        for agent in (order_agent, support_agent):
            if agent is not None:
                return getattr(agent, "FRAMEWORK", "langgraph")
        from app.config import Settings
        return "langgraph" if Settings().agent_framework == "langgraph" else "crewai"

    # ------------------------------------------------------------------ lifecycle
    async def start(self) -> "ManagerAgent":
        if self.toolbox is None:
            self.toolbox = await MCPToolbox().start()
        crew = self.framework == "crewai"
        if self._llm is None and not crew and (self.agents["order"] is None or self.agents["support"] is None):
            from agents.llm import get_llm
            self._llm = get_llm("agent")
        if crew and (self.agents["order"] is None or self.agents["support"] is None):
            from agents.crew.agents import CrewOrderAgent, CrewSupportAgent
            from agents.crew.llm import crew_llm
            shared = crew_llm("agent", model=self._llm)          # one model object for both CrewAI agents
            self.agents["order"] = self.agents["order"] or CrewOrderAgent(llm=shared, toolbox=self.toolbox)
            self.agents["support"] = self.agents["support"] or CrewSupportAgent(llm=shared, toolbox=self.toolbox)
        if self.agents["order"] is None:
            self.agents["order"] = OrderAgent(llm=self._llm, toolbox=self.toolbox)
        if self.agents["support"] is None:
            self.agents["support"] = SupportAgent(llm=self._llm, toolbox=self.toolbox)
        for agent in self.agents.values():
            if agent.graph is None:
                await agent.start()
        if self.classifier is None:
            self.classifier = self._default_classifier()
        if self.guardrails is None:
            self.guardrails = self._default_guardrails()
        if self.notifier is None:
            from app.notify import Notifier
            self.notifier = Notifier()
        self.graph = self._build_graph()
        return self

    @staticmethod
    def _default_guardrails():
        import os
        from pathlib import Path

        from app.config import settings
        from app.store import Store
        from guardrails.moderation import get_moderator
        from guardrails.pipeline import Guardrails
        store = Store(Path(os.getenv("STORE_EXCEL_PATH") or settings.store_excel_path))
        return Guardrails(moderator=get_moderator(), store=store)

    def _default_classifier(self):
        from app.config import Settings
        if self._router_llm is None and Settings().use_offline_llm:
            return self.rules          # offline: instant keyword routing instead of a slow local LLM call
        try:
            router_llm = self._router_llm
            if self.framework == "crewai":
                from agents.crew.manager_flow import CrewRouterClassifier
                return CrewRouterClassifier(router_llm, self.rules)        # a CrewAI Agent with structured output
            if router_llm is None:
                from agents.llm import get_llm
                router_llm = get_llm("router")
            return LLMClassifier(router_llm, self.rules)
        except Exception:  # noqa: BLE001 - no API key: keyword rules only
            return self.rules

    async def close(self) -> None:
        if self._own_toolbox and self.toolbox:
            await self.toolbox.close()

    async def __aenter__(self) -> "ManagerAgent":
        return await self.start()

    async def __aexit__(self, *exc: Any) -> None:
        await self.close()

    def session(self, session_id: str) -> Session:
        return self.sessions.setdefault(session_id, Session())

    # ------------------------------------------------------------------ routing
    async def _pending_agent(self, session_id: str) -> str | None:
        for name, agent in self.agents.items():
            if await agent.pending_confirmation(session_id):
                return name
        return None

    async def decide(self, session_id: str, text: str) -> tuple[str, RouteDecision]:
        """Returns (route, decision). route is 'order', 'support' or 'manager'."""
        s = self.session(session_id)
        lang = detect_language(text) if text.strip() else s.language

        pending = await self._pending_agent(session_id)
        if pending and parse_yes_no(text) is not None:
            return pending, RouteDecision(intent="follow_up", language=s.language, confidence=1.0,
                                          reason="answer to a pending confirmation")
        choice = menu_choice(text)
        if choice:
            return "manager", RouteDecision(intent=choice,
                                            language=s.preferred or (s.language if lang == "en" else lang),
                                            confidence=1.0, reason="menu choice")

        decision = self.rules.classify(text, s.active, s.last_bot())
        if decision.confidence < self.STRONG and not isinstance(self.classifier, RuleClassifier):
            decision = await self.classifier.aclassify(text, s.active, s.last_bot())
        if lang != "en":                      # the script we can see beats a guess
            decision.language = lang
        if s.preferred:                       # ...and the language the customer picked beats both
            decision.language = s.preferred

        if decision.intent == "follow_up":
            route = s.active or pending
            if route is None:
                decision.intent, route = "unclear", "manager"
            return route, decision
        agent = INTENT_TO_AGENT[decision.intent]
        return (agent or "manager"), decision

    # ------------------------------------------------------------------ graph
    async def _node_agent(self, state: ManagerState, name: str) -> ManagerState:
        sid, text = state["session_id"], state["text"]
        s = self.session(sid)
        decision = RouteDecision(**state["decision"])
        pending = await self._pending_agent(sid)
        if pending and pending != name:            # moving on: the other agent's pending action is dropped
            await self.agents[pending].confirm(sid, False)
        message = text
        if s.last_agent and s.last_agent != name and s.transcript:
            message = (f"{text}\n\n[Context - earlier in this chat (handled by another assistant):\n"
                       f"{s.context()}]")
        # Tamil script, Tanglish, Hindi, Hinglish or English - answer the way the customer writes
        style = reply_style(text, decision.language) if detect_language(text) == decision.language \
            else decision.language
        token = REPLY_STYLE.set(style)
        try:
            reply = await self.agents[name].chat(sid, message)
        finally:
            REPLY_STYLE.reset(token)
        reply.intent, reply.language = decision.intent, decision.language
        if name == "support":
            self._track_faq(s, reply)
        s.active, s.last_agent = name, name
        return {"reply": reply}

    async def _node_manager(self, state: ManagerState) -> ManagerState:
        s = self.session(state["session_id"])
        d = RouteDecision(**state["decision"])
        lang = d.language
        if d.intent == "greeting":
            text, options = f"{t(lang, 'greeting')}\n\n{t(lang, 'menu')}", menu_options(lang)
            s.active = None
        elif d.intent in {"new_order", "existing_order", "faq"}:   # a menu choice
            text, options = t(lang, d.intent), []
            s.active = "support" if d.intent == "faq" else "order"
        elif d.intent == "off_topic":
            text, options = f"{t(lang, 'off_topic')}\n\n{t(lang, 'menu')}", menu_options(lang)
            s.active = None                         # menu shown: the next message starts fresh
        else:
            text, options = f"{t(lang, 'unclear')}\n\n{t(lang, 'menu')}", menu_options(lang)
            s.active = None
        s.last_agent = "manager"
        return {"reply": AgentReply(text=text, agent=self.AGENT_NAME, intent=d.intent, language=lang,
                                    options=options)}

    def _build_graph(self):
        if self.framework == "crewai":
            from agents.crew.manager_flow import CrewRouteGraph
            return CrewRouteGraph(self)                     # CrewAI Flow: route -> order / support / manager

        async def route(state: ManagerState) -> ManagerState:
            if state.get("route") and state.get("decision"):       # already decided (in parallel with moderation)
                return {}
            r, decision = await self.decide(state["session_id"], state["text"])
            return {"route": r, "decision": decision.model_dump()}

        async def order(state: ManagerState) -> ManagerState:
            return await self._node_agent(state, "order")

        async def support(state: ManagerState) -> ManagerState:
            return await self._node_agent(state, "support")

        async def manager(state: ManagerState) -> ManagerState:
            return await self._node_manager(state)

        g = StateGraph(ManagerState)
        g.add_node("route", route)
        g.add_node("order", order)
        g.add_node("support", support)
        g.add_node("manager", manager)
        g.add_edge(START, "route")
        g.add_conditional_edges("route", lambda st: st["route"],
                                {"order": "order", "support": "support", "manager": "manager"})
        for node in ("order", "support", "manager"):
            g.add_edge(node, END)
        return g.compile()

    def _track_faq(self, s: Session, reply: AgentReply) -> None:
        """After N support answers in a row without an FAQ match, offer a human automatically."""
        if "create_support_ticket" in reply.tools_used or reply.sources:
            s.failed_faq = 0
            return
        if "search_faq" in reply.tools_used:
            s.failed_faq += 1
            if s.failed_faq >= rules["escalation"]["auto_escalate_after_failed_answers"]:
                lang = reply.language or s.language
                reply.text += f"\n\n{t(lang, 'offer_human')}"
                reply.options = [{"label": t(lang, "opt_human"), "value": "I want to talk to a person"}]
                s.failed_faq = 0

    # ------------------------------------------------------------------ public API
    def set_language(self, session_id: str, language: str | None) -> None:
        """language: en / ta / hi to always reply in it, or auto / None to follow the customer's messages."""
        s = self.session(session_id)
        s.preferred = language if language in {"en", "ta", "hi"} else None
        if s.preferred:
            s.language = s.preferred
            if s.handoff:
                s.handoff.language = s.preferred

    async def chat(self, session_id: str, text: str, language: str | None = None) -> AgentReply:
        s = self.session(session_id)
        run_id = str(uuid.uuid4())
        if language is not None:
            self.set_language(session_id, language)

        check = self.guardrails.precheck(session_id, text)                    # 1a. instant input checks
        if check.allowed and s.handoff and s.handoff.active:                 # live chat with a person
            check = await self.guardrails.moderate(session_id, check)
            if check.allowed:
                return self._customer_to_human(session_id, s, check.text, run_id)
        elif check.allowed:
            # 1b. moderation and routing run at the same time; greetings / menu taps skip the API moderation
            light = bool(menu_choice(check.text) or GREETING.match(check.text))
            check, (route, decision) = await asyncio.gather(
                self.guardrails.moderate(session_id, check, light=light), self.decide(session_id, check.text))
        if not check.allowed:
            lang = check.language if check.language != "en" else s.language
            from guardrails.pipeline import FLAG_MESSAGE, msg
            reply_text = msg(lang, FLAG_MESSAGE[check.flags[-1]])   # in the chat's language
            options = [{"label": t(lang, "opt_human"), "value": "I want to talk to a person"}] if check.offer_human else []
            s.transcript += [("Customer", "[message blocked by guardrails]"), ("ShopBot", reply_text)]
            emit({"type": "route", "agent": "guardrail", "label": "🛡️ Safety check"})
            return AgentReply(text=reply_text, agent="guardrail", intent="blocked", language=lang,
                              flags=check.flags, options=options, run_id=run_id)
        emit({"type": "route", "agent": route, "intent": decision.intent,
              "label": AGENT_LABELS.get(route, "🤖 ShopBot")})

        from app.config import settings                                      # 2. answer
        config = {"run_id": run_id, "run_name": self.RUN_NAME, "tags": [self.AGENT_NAME, settings.app_env],
                  "metadata": {"session_id": session_id, "agent": self.AGENT_NAME},
                  "callbacks": tracing.callbacks()}
        result = await self.graph.ainvoke({"session_id": session_id, "text": check.text, "route": route,
                                           "decision": decision.model_dump()}, config)
        reply: AgentReply = result["reply"]

        out = self.guardrails.check_output(session_id, reply.text, reply.language or s.language)   # 3. output
        reply.text = "\n\n".join(check.notices + [out.text]) if check.notices else out.text
        reply.flags = check.flags + reply.flags + out.flags

        s.language = reply.language or s.language
        await self._maybe_start_handoff(session_id, s, reply)
        s.transcript += [("Customer", check.text), ("ShopBot", reply.text)]
        s.transcript = s.transcript[-40:]
        if s.handoff and s.handoff.active:
            self._notify_in_background(s, check.text, reply.text)
        if reply.agent == self.AGENT_NAME:
            reply.run_id = run_id
        return reply

    # ------------------------------------------------------------------ human handoff
    async def _maybe_start_handoff(self, session_id: str, s: Session, reply: AgentReply) -> None:
        """If this turn created an escalation ticket, switch the chat to a live human handoff."""
        if s.handoff and s.handoff.active:
            return
        for e in reply.events:
            if e["tool"] != "create_support_ticket" or not e.get("ok"):
                continue
            m = TICKET_RE.search(e.get("message", ""))
            if not m:
                continue
            ticket = await self.toolbox.call("get_ticket_status", {"ticket_id": m.group(0)})
            if ticket.get("category") != "Escalation" and ticket.get("channel") != "Live chat":
                continue
            lang = reply.language or s.language
            s.handoff = Handoff(ticket_id=m.group(0), language=lang,
                                ticket={k: v for k, v in ticket.items() if k != "ok"})
            key = "started" if within_support_hours() else "started_after_hours"
            notice = ht(lang, key, ticket=m.group(0), hours=rules["store"]["support_hours"],
                        email_hours=rules["escalation"]["email_response_hours"])
            s.handoff.add("system", notice)
            reply.text = f"{reply.text}\n\n{notice}"
            reply.intent = "human_handoff"
            reply.options = [{"label": ht(lang, "opt_back"), "value": "back to bot"}]
            reply.handoff = s.handoff.public()
            emit({"type": "route", "agent": "human", "label": "🙋 Connecting you to a person"})
            return

    def _notify_in_background(self, s: Session, customer_text: str, bot_text: str) -> None:
        h = s.handoff
        if h is None or h.notified:
            return
        h.notified = {"status": "sending"}
        transcript = list(s.transcript)

        async def send() -> None:
            try:
                h.notified = await asyncio.to_thread(self.notifier.notify_escalation, h.ticket, transcript)
            except Exception as exc:  # noqa: BLE001
                h.notified = {"delivered": False, "error": str(exc)[:200]}

        task = asyncio.create_task(send())
        self._background.add(task)
        task.add_done_callback(self._background.discard)

    def _customer_to_human(self, session_id: str, s: Session, text: str, run_id: str) -> AgentReply:
        h = s.handoff
        lang = s.language
        if wants_bot(text):
            h.status = "closed"
            msg = ht(lang, "back", ticket=h.ticket_id)
            h.add("system", msg)
            s.transcript += [("Customer", text), ("ShopBot", msg)]
            s.active, s.last_agent = None, "manager"
            return AgentReply(text=msg, agent=self.AGENT_NAME, intent="handoff_ended", language=lang,
                              options=menu_options(lang), run_id=run_id, handoff=h.public())
        h.add("customer", text)
        s.transcript.append(("Customer", text))
        if h.status == "waiting":
            msg = ht(lang, "queued", ticket=h.ticket_id)
            return AgentReply(text=msg, agent="human-queue", intent="handoff", language=lang, run_id=run_id,
                              options=[{"label": ht(lang, "opt_back"), "value": "back to bot"}], handoff=h.public())
        return AgentReply(text="", agent="human", intent="handoff", language=lang, run_id=run_id,
                          handoff=h.public())

    def handoffs(self, include_closed: bool = False) -> list[dict]:
        out = [{"session_id": sid, **sess.handoff.public()} for sid, sess in self.sessions.items()
               if sess.handoff and (include_closed or sess.handoff.active)]
        return sorted(out, key=lambda h: (h["status"] != "waiting", -h["waiting_s"]))

    def handoff_state(self, session_id: str, since: int = 0) -> dict | None:
        s = self.sessions.get(session_id)
        return s.handoff.public(since) if s and s.handoff else None

    def _require_handoff(self, session_id: str) -> Handoff:
        s = self.sessions.get(session_id)
        if not s or not s.handoff:
            raise KeyError(f"No live chat for session {session_id}")
        return s.handoff

    def join_handoff(self, session_id: str, agent_name: str) -> dict:
        h = self._require_handoff(session_id)
        if h.status == "closed":
            raise ValueError("This chat has already ended")
        if h.status == "waiting":
            import time as _time
            h.status, h.agent_name, h.joined = "connected", agent_name, _time.time()
            msg = ht(h.language, "joined", agent=agent_name)
            h.add("system", msg)
            self.sessions[session_id].transcript.append(("ShopBot", msg))
        return h.public()

    def agent_message(self, session_id: str, text: str, agent_name: str | None = None) -> dict:
        from guardrails.pii import mask_cards, mask_secrets
        h = self._require_handoff(session_id)
        if h.status == "closed":
            raise ValueError("This chat has already ended")
        if h.status == "waiting":
            self.join_handoff(session_id, agent_name or "Support Team")
        clean, _ = mask_cards(text.strip())
        clean, _ = mask_secrets(clean)
        h.add("agent", clean)
        self.sessions[session_id].transcript.append(("Support", clean))
        return h.public()

    def close_handoff(self, session_id: str) -> dict:
        h = self._require_handoff(session_id)
        if h.status != "closed":
            h.status = "closed"
            msg = ht(h.language, "closed", agent=h.agent_name or "Our support team")
            h.add("system", msg)
            s = self.sessions[session_id]
            s.transcript.append(("ShopBot", msg))
            s.active, s.last_agent = None, "manager"
        return h.public()

    async def confirm(self, session_id: str, approved: bool) -> AgentReply:
        name = await self._pending_agent(session_id)
        if not name:
            lang = self.session(session_id).language
            return AgentReply(text=t(lang, "nothing_pending"), agent=self.AGENT_NAME, language=lang)
        reply = await self.agents[name].confirm(session_id, approved)
        out = self.guardrails.check_output(session_id, reply.text, self.session(session_id).language)
        reply.text, reply.flags = out.text, out.flags
        s = self.session(session_id)
        s.transcript += [("Customer", "Confirm" if approved else "Cancel"), ("ShopBot", reply.text)]
        return reply

    async def pending_confirmation(self, session_id: str) -> dict | None:
        name = await self._pending_agent(session_id)
        return await self.agents[name].pending_confirmation(session_id) if name else None

    def history(self, session_id: str) -> list[tuple[str, str]]:
        return list(self.session(session_id).transcript)

    def reset(self, session_id: str) -> None:
        self.sessions.pop(session_id, None)
        if self.guardrails:
            self.guardrails.forget(session_id)

    def feedback(self, reply: AgentReply, good: bool, comment: str | None = None) -> bool:
        return tracing.send_feedback(reply.run_id, 1.0 if good else 0.0, comment)
