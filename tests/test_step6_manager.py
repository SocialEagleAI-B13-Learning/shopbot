"""Step 6: the Manager agent - routing, menus, follow-ups, handoff context, confirmations, auto-escalation."""
import pytest

import mcp_server.server as srv
from agents.manager import TEXT, ManagerAgent, menu_options
from agents.mcp_bridge import MCPToolbox
from agents.order_agent import OrderAgent
from agents.router import RouteDecision, RuleClassifier
from agents.support_agent import SupportAgent
from app.store import Store
from tests.test_step4_order_agent import ScriptedLLM, call, say


@pytest.fixture
async def toolbox(store_path, tmp_path, monkeypatch):
    monkeypatch.setenv("STORE_EXCEL_PATH", str(store_path))
    monkeypatch.setenv("CHROMA_DIR", str(tmp_path / "chroma"))
    monkeypatch.setenv("EMBEDDINGS_PROVIDER", "local")
    srv._faq = None
    tb = await MCPToolbox("memory").start()
    yield tb
    await tb.close()
    srv._faq = None


@pytest.fixture
def build(toolbox):
    async def _build(order_script=(), support_script=(), classifier=None):
        o_llm = ScriptedLLM(script=list(order_script), calls=[])
        s_llm = ScriptedLLM(script=list(support_script), calls=[])
        m = await ManagerAgent(toolbox=toolbox, classifier=classifier or RuleClassifier(),
                               order_agent=OrderAgent(llm=o_llm, toolbox=toolbox),
                               support_agent=SupportAgent(llm=s_llm, toolbox=toolbox)).start()
        return m, o_llm, s_llm
    return _build


# ------------------------------------------------------------------ greetings & menus
@pytest.mark.parametrize("text,lang,word", [("hi", "en", "Welcome"), ("வணக்கம்", "ta", "வரவேற்கிறோம்"),
                                            ("नमस्ते", "hi", "स्वागत")])
async def test_greeting_with_menu_in_language(build, text, lang, word):
    m, o, s = await build()
    r = await m.chat("S", text)
    assert r.agent == "manager" and r.intent == "greeting" and r.language == lang
    assert word in r.text and [x["value"] for x in r.options] == ["1", "2", "3"]
    assert o.calls == [] and s.calls == []                      # no LLM cost for a greeting


@pytest.mark.parametrize("text", ["asdfgh", "ok", "hmm"])
async def test_unclear_asks_new_existing_or_question(build, text):
    m, _, _ = await build()
    r = await m.chat("S", text)
    assert r.intent == "unclear" and "new order" in r.text.lower() and "existing order" in r.text.lower()
    assert len(r.options) == 3


async def test_off_topic_declined_with_menu(build):
    m, _, _ = await build()
    r = await m.chat("S", "what's the weather today?")
    assert r.intent == "off_topic" and "shopping assistant" in r.text and r.options


@pytest.mark.parametrize("choice,intent,active", [("1", "new_order", "order"), ("2", "existing_order", "order"),
                                                  ("3", "faq", "support")])
async def test_menu_choices(build, choice, intent, active):
    m, _, _ = await build()
    r = await m.chat("S", choice)
    assert r.intent == intent and m.session("S").active == active and r.text == TEXT["en"][intent]


async def test_menu_choice_keeps_session_language(build):
    m, _, _ = await build()
    await m.chat("S", "வணக்கம்")
    r = await m.chat("S", "2")
    assert r.text == TEXT["ta"]["existing_order"]


def test_menu_options_translated():
    assert menu_options("hi")[0]["label"] == TEXT["hi"]["opt_new"]


# ------------------------------------------------------------------ routing to agents
async def test_shopping_goes_to_order_agent(build):
    m, o, s = await build(order_script=[say("Here are black tees!")])
    r = await m.chat("S", "show me black t-shirts")
    assert r.agent == "order-agent" and r.intent == "new_order" and r.text == "Here are black tees!"
    assert s.calls == []


async def test_policy_goes_to_support_agent(build):
    m, o, s = await build(support_script=[call("search_faq", query="refund time"), say("5-7 days.\nSource: Payments")])
    r = await m.chat("S", "how long do refunds take?")
    assert r.agent == "support-agent" and r.sources and o.calls == []


async def test_order_id_goes_to_order_agent(build):
    m, _, _ = await build(order_script=[call("get_order_status", order_id="SB10002", email="priya@example.com"),
                                        say("Shipped, arriving 10 Dec.")])
    r = await m.chat("S", "SB10002 priya@example.com")
    assert r.agent == "order-agent" and r.events[0]["tool"] == "get_order_status"


async def test_human_request_goes_to_support(build):
    m, _, _ = await build(support_script=[say("Sure, may I have your name and email?")])
    r = await m.chat("S", "I want to talk to a real person")
    assert r.agent == "support-agent" and r.intent == "human_handoff"


async def test_follow_up_stays_with_active_agent(build):
    m, o, _ = await build(order_script=[say("Which size?"), call("add_to_cart", product_id="TS01", size="L"),
                                        say("Added L")])
    await m.chat("S", "black tee please")
    r = await m.chat("S", "L")
    assert r.agent == "order-agent" and r.intent == "follow_up" and r.text == "Added L"


async def test_follow_up_without_agent_is_unclear(build):
    m, _, _ = await build()
    assert (await m.chat("S", "L")).intent == "unclear"


async def test_after_menu_the_old_agent_does_not_keep_the_chat(build):
    m, _, _ = await build(order_script=[say("Which size?")])
    await m.chat("S", "black tee please")
    await m.chat("S", "tell me a joke")
    assert (await m.chat("S", "hmm")).agent == "manager"


async def test_switching_agents_passes_context(build):
    m, o, s = await build(order_script=[say("The Anarkali kurti is ₹1,299.")],
                          support_script=[call("search_faq", query="return kurti"), say("7 days.\nSource: Returns")])
    await m.chat("S", "show me kurtis")
    await m.chat("S", "what is your return policy?")
    sent = s.calls[0][-1].content
    assert "Context - earlier in this chat" in sent and "Anarkali kurti" in sent and "show me kurtis" in sent


async def test_same_agent_gets_no_context_note(build):
    m, o, _ = await build(order_script=[say("a"), say("b")])
    await m.chat("S", "show me kurtis")
    await m.chat("S", "show me sarees")
    assert "Context" not in o.calls[1][-1].content


async def test_sessions_are_independent(build):
    m, _, _ = await build(order_script=[say("Which size?")])
    await m.chat("A", "black tee please")
    assert m.session("A").active == "order" and m.session("B").active is None
    assert (await m.chat("B", "L")).intent == "unclear"


# ------------------------------------------------------------------ confirmations through the manager
CUST = {"name": "Ravi Shankar", "email": "ravi@example.com", "phone": "9876543210", "city": "Chennai",
        "address": "1 Main Road", "pincode": "600001", "payment_mode": "UPI"}


async def _pending_order(build, *after):
    m, o, s = await build(order_script=[call("place_order", items=[{"product_id": "KI01", "size": "M"}], **CUST),
                                        *after])
    r = await m.chat("S", "buy the anarkali kurti M, Ravi Shankar ravi@example.com 9876543210 1 Main Road Chennai 600001 UPI")
    return m, o, s, r


@pytest.mark.parametrize("answer", ["yes", "ஆம்", "हाँ"])
async def test_yes_goes_to_waiting_agent(build, store_path, answer):
    m, _, _, r = await _pending_order(build, say("Order SB10017 placed!"))
    assert r.needs_confirmation and await m.pending_confirmation("S")
    r2 = await m.chat("S", answer)
    assert r2.agent == "order-agent" and r2.text == "Order SB10017 placed!"
    assert Store(store_path).list_orders("ravi@example.com")


async def test_confirm_button_through_manager(build, store_path):
    m, _, _, _ = await _pending_order(build, say("Placed!"))
    r = await m.confirm("S", True)
    assert r.text == "Placed!" and Store(store_path).list_orders("ravi@example.com")


async def test_cancel_button_through_manager(build, store_path):
    m, _, _, _ = await _pending_order(build, say("No problem."))
    await m.confirm("S", False)
    assert Store(store_path).list_orders("ravi@example.com") == []


async def test_confirm_with_nothing_pending(build):
    m, _, _ = await build()
    assert "nothing waiting" in (await m.confirm("S", True)).text


async def test_question_while_order_pending_drops_the_pending_order(build, store_path):
    m, _, s, _ = await _pending_order(build, say("Okay, not placed."))
    s.script += [call("search_faq", query="refund"), say("Refunds take 5-7 days.\nSource: Payments")]
    r = await m.chat("S", "how long do refunds take?")
    assert r.agent == "support-agent" and await m.pending_confirmation("S") is None
    assert Store(store_path).list_orders("ravi@example.com") == []


# ------------------------------------------------------------------ automatic escalation offer
async def test_offer_human_after_two_unanswered_questions(build):
    m, _, _ = await build(support_script=[call("search_faq", query="laptops"), say("I don't know."),
                                          call("search_faq", query="drones"), say("Not sure.")])
    first = await m.chat("S", "what is your laptop policy?")
    assert "support team" not in first.text
    second = await m.chat("S", "what is your drone policy?")
    assert "connect you with our support team" in second.text
    assert second.options[0]["value"] == "I want to talk to a person"


async def test_answered_question_resets_counter(build):
    m, _, _ = await build(support_script=[call("search_faq", query="laptops"), say("I don't know."),
                                          call("search_faq", query="refund"), say("5-7 days.\nSource: Payments"),
                                          call("search_faq", query="drones"), say("Not sure.")])
    for q in ["what is your laptop policy?", "how long do refunds take?", "what is your drone policy?"]:
        r = await m.chat("S", q)
    assert "support team" not in r.text


# ------------------------------------------------------------------ LLM router integration
class ScriptedClassifier:
    def __init__(self, *decisions):
        self.decisions, self.calls = list(decisions), []

    async def aclassify(self, text, active=None, last_bot=""):
        self.calls.append((text, active, last_bot))
        return self.decisions.pop(0)


async def test_llm_router_used_for_ambiguous_messages(build):
    clf = ScriptedClassifier(RouteDecision(intent="faq", language="en", confidence=0.8))
    m, _, s = await build(support_script=[say("Here's how it works.")], classifier=clf)
    r = await m.chat("S", "something about my money")
    assert r.agent == "support-agent" and clf.calls[0][0] == "something about my money"


async def test_llm_router_skipped_for_confident_rules(build):
    clf = ScriptedClassifier()
    m, _, _ = await build(classifier=clf)
    await m.chat("S", "hello")
    assert clf.calls == []


async def test_visible_script_overrides_llm_language(build):
    clf = ScriptedClassifier(RouteDecision(intent="new_order", language="en", confidence=0.7))
    m, _, _ = await build(order_script=[say("ok")], classifier=clf)
    r = await m.chat("S", "ஏதாவது நல்லது காட்டுங்கள்")
    assert r.language == "ta"


# ------------------------------------------------------------------ misc
async def test_transcript_and_reset(build):
    m, _, _ = await build()
    await m.chat("S", "hi")
    assert m.history("S")[0] == ("Customer", "hi") and m.history("S")[1][0] == "ShopBot"
    m.reset("S")
    assert m.history("S") == []


async def test_manager_reply_has_run_id(build):
    m, _, _ = await build()
    assert (await m.chat("S", "hi")).run_id


async def test_default_classifier_without_key_is_rules(toolbox, monkeypatch):
    import agents.llm as llm_mod
    from app.config import Settings
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setattr(llm_mod, "settings", Settings(), raising=False)
    m = ManagerAgent(toolbox=toolbox, order_agent=OrderAgent(llm=ScriptedLLM(script=[], calls=[]), toolbox=toolbox),
                     support_agent=SupportAgent(llm=ScriptedLLM(script=[], calls=[]), toolbox=toolbox))
    await m.start()
    assert isinstance(m.classifier, RuleClassifier)
