"""Step 4: the Order agent graph, tested with a scripted fake LLM (no OpenAI calls, no cost).

The fake LLM plays back pre-written responses (tool calls or text), so we can check that the
graph, MCP tools, confirmation pause and session handling behave correctly every time.
"""
import json
import sys
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from agents.mcp_bridge import MCPToolbox, _strip_hidden
from agents.order_agent import (CONFIRM_TOOLS, ORDER_TOOLS, OrderAgent, parse_yes_no, trim_history)
from app.store import Store

CUST = {"name": "Ravi Shankar", "email": "ravi@example.com", "phone": "9876543210", "city": "Chennai",
        "address": "1 Main Road", "pincode": "600001"}


class ScriptedLLM(BaseChatModel):
    """Returns the next scripted message each time it is called and records what it was sent."""
    script: list = []
    calls: list = []
    bound_tools: list = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        self.bound_tools = list(tools)
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        self.calls.append(list(messages))
        if not self.script:
            raise AssertionError("ScriptedLLM ran out of responses")
        return ChatResult(generations=[ChatGeneration(message=self.script.pop(0))])


_ids = iter(range(10_000))


def call(name: str, /, **args: Any) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"c{next(_ids)}"}])


def say(text: str) -> AIMessage:
    return AIMessage(content=text)


@pytest.fixture
async def toolbox(store_path, monkeypatch):
    monkeypatch.setenv("STORE_EXCEL_PATH", str(store_path))
    tb = await MCPToolbox("memory").start()
    yield tb
    await tb.close()


@pytest.fixture
def make_agent(toolbox):
    agents = []

    async def _make(*script: AIMessage) -> tuple[OrderAgent, ScriptedLLM]:
        llm = ScriptedLLM(script=list(script), calls=[])
        agent = await OrderAgent(llm=llm, toolbox=toolbox).start()
        agents.append(agent)
        return agent, llm
    return _make


# =========================================================== yes / no understanding
@pytest.mark.parametrize("text", ["yes", "Yes!", "ok", "OK.", "sure", "confirm", "go ahead", "place it",
                                  "haan", "haan ji", "theek hai", "ஆம்", "சரி", "aama", "sari", "हाँ", "हां",
                                  "ठीक है", "जी", "yes please", "ok da"])
def test_parse_yes(text):
    assert parse_yes_no(text) is True


@pytest.mark.parametrize("text", ["no", "No.", "nope", "cancel", "don't", "wait", "nahi", "nahin",
                                  "வேண்டாம்", "இல்லை", "venda", "illa", "नहीं", "ना", "रुको", "no thanks"])
def test_parse_no(text):
    assert parse_yes_no(text) is False


@pytest.mark.parametrize("text", ["", "change the size to M", "what is the delivery date for Madurai please",
                                  "add one more kurti", "SB10002", "yes but change size to XL and colour"])
def test_parse_other(text):
    assert parse_yes_no(text) is None


# =========================================================== helpers
def test_trim_history_short_unchanged():
    msgs = [HumanMessage("a"), AIMessage("b")]
    assert trim_history(msgs, 10) == msgs


def test_trim_history_starts_with_human():
    msgs = []
    for i in range(30):
        msgs += [HumanMessage(f"q{i}"), call("view_cart"), ToolMessage("{}", tool_call_id="x"), AIMessage(f"a{i}")]
    out = trim_history(msgs, 10)
    assert isinstance(out[0], HumanMessage) and len(out) <= 10


def test_strip_hidden_removes_session_id():
    schema = {"type": "object", "properties": {"session_id": {"type": "string"}, "qty": {"type": "integer"}},
              "required": ["session_id", "qty"]}
    out = _strip_hidden(schema)
    assert "session_id" not in out["properties"] and out["required"] == ["qty"]
    assert "session_id" in schema["properties"]          # original untouched


# =========================================================== what the LLM is given
async def test_llm_gets_exactly_the_order_tools(make_agent):
    _, llm = await make_agent()
    assert [t.name for t in llm.bound_tools] == ORDER_TOOLS
    assert "get_ticket_status" not in ORDER_TOOLS


async def test_llm_never_sees_session_id(make_agent):
    from langchain_core.utils.function_calling import convert_to_openai_tool
    _, llm = await make_agent()
    for t in llm.bound_tools:
        assert "session_id" not in json.dumps(convert_to_openai_tool(t))


async def test_system_prompt(make_agent):
    agent, llm = await make_agent(say("Hello! How can I help?"))
    await agent.chat("s", "hi")
    system = llm.calls[0][0]
    assert isinstance(system, SystemMessage)
    for phrase in ["Wednesday, 09 December 2026", "last 4 digits", "Tamil", "Hindi", "NEVER invent"]:
        assert phrase in system.content


# =========================================================== conversations
async def test_plain_answer(make_agent):
    agent, _ = await make_agent(say("We deliver across India!"))
    r = await agent.chat("s", "Do you deliver to Ooty?")
    assert r.text == "We deliver across India!" and r.tools_used == [] and not r.needs_confirmation


async def test_search_and_add_uses_real_tools(make_agent, store_path):
    agent, llm = await make_agent(call("search_products", query="black tshirt"),
                                  call("add_to_cart", product_id="TS01", size="L", qty=2),
                                  say("Added 2 black tees (L) to your cart."))
    r = await agent.chat("S1", "2 black tees size L")
    assert r.tools_used == ["search_products", "add_to_cart"]
    assert all(e["ok"] for e in r.events)
    tool_result = json.loads(llm.calls[1][-1].content)          # what the LLM saw after searching
    assert tool_result["results"][0]["product_id"] == "TS01"
    assert Store(store_path).view_cart("S1")["item_count"] == 2


async def test_session_injected_and_isolated(make_agent, store_path):
    agent, _ = await make_agent(call("add_to_cart", product_id="KI01", size="M"), say("Done"))
    await agent.chat("alice", "add kurti M")
    s = Store(store_path)
    assert s.view_cart("alice")["item_count"] == 1
    assert s.view_cart("bob")["item_count"] == 0


async def test_business_error_reaches_llm(make_agent):
    agent, llm = await make_agent(call("add_to_cart", product_id="TS01", size="M"),
                                  say("Sorry, size M is out of stock. S, L, XL and XXL are available."))
    r = await agent.chat("s", "black tee in M")
    assert r.events[0] == {"tool": "add_to_cart", "ok": False, "error": "out_of_stock",
                           "message": "Sorry, Classic Crew Neck Cotton T-Shirt in size M is out of stock."}
    assert "out of stock" in llm.calls[1][-1].content


async def test_invalid_tool_args_do_not_crash(make_agent):
    agent, _ = await make_agent(call("view_cart", payment_mode="Bitcoin"), say("Let me fix that."))
    r = await agent.chat("s", "cart")
    assert r.events[0]["ok"] is False and r.events[0]["error"] == "invalid_arguments"


# =========================================================== confirmation gate
def place(**extra):
    return call("place_order", **{**CUST, "payment_mode": "UPI", **extra})


async def _cart_then_place(make_agent, *after):
    agent, llm = await make_agent(call("add_to_cart", product_id="TS01", size="L", qty=2), say("Added."),
                                  place(), *after)
    await agent.chat("S", "2 black tees L")
    r = await agent.chat("S", "my details ...")
    return agent, llm, r


async def test_place_order_pauses_for_confirmation(make_agent, store_path):
    agent, _, r = await _cart_then_place(make_agent)
    assert r.needs_confirmation
    action = r.confirmation["actions"][0]
    assert action["tool"] == "place_order" and action["total"] == 1077
    assert "2 x Classic Crew Neck Cotton T-Shirt (Black, L)" in action["items"][0]
    assert "Place this order?" in r.text
    assert Store(store_path).list_orders(CUST["email"]) == []            # nothing placed yet
    assert await agent.pending_confirmation("S") is not None


async def test_confirm_places_order(make_agent, store_path):
    agent, _, _ = await _cart_then_place(make_agent, say("Order SB10017 placed!"))
    r = await agent.confirm("S", True)
    assert r.text == "Order SB10017 placed!" and not r.needs_confirmation
    assert r.events[0]["tool"] == "place_order" and r.events[0]["ok"]
    assert [o["order_id"] for o in Store(store_path).list_orders(CUST["email"])] == ["SB10017"]
    assert await agent.pending_confirmation("S") is None


async def test_decline_places_nothing(make_agent, store_path):
    agent, llm, _ = await _cart_then_place(make_agent, say("No problem - what would you like to change?"))
    before = Store(store_path).check_stock("TS01", "L")["stock"]
    r = await agent.confirm("S", False)
    assert "change" in r.text
    assert Store(store_path).list_orders(CUST["email"]) == []
    assert Store(store_path).check_stock("TS01", "L")["stock"] == before
    assert "not_confirmed" in llm.calls[-1][-1].content


@pytest.mark.parametrize("answer,placed", [("yes", True), ("ஆம்", True), ("हाँ", True), ("haan", True),
                                           ("no", False), ("வேண்டாம்", False), ("नहीं", False)])
async def test_yes_no_typed_in_chat(make_agent, store_path, answer, placed):
    agent, _, _ = await _cart_then_place(make_agent, say("ok"))
    await agent.chat("S", answer)
    assert bool(Store(store_path).list_orders(CUST["email"])) is placed


async def test_new_request_while_pending_cancels_pending(make_agent, store_path):
    agent, _, _ = await _cart_then_place(make_agent, say("Sure, not placed."),
                                         call("update_cart_item", product_id="TS01", size="L", qty=1),
                                         say("Updated to 1 tee."))
    r = await agent.chat("S", "actually make it just one tee")
    assert r.text == "Updated to 1 tee." and not r.needs_confirmation
    assert Store(store_path).list_orders(CUST["email"]) == []
    assert Store(store_path).view_cart("S")["item_count"] == 1


async def test_confirm_with_nothing_pending(make_agent):
    agent, _ = await make_agent()
    assert "nothing waiting" in (await agent.confirm("S", True)).text


async def test_confirmation_summary_direct_items_card_express(make_agent):
    agent, _ = await make_agent(place(items=[{"product_id": "KI01", "size": "M", "qty": 1}],
                                      payment_mode="Card", card_last4="4242", express=True))
    r = await agent.chat("S", "buy anarkali M, card 4242, express")
    a = r.confirmation["actions"][0]
    assert a["items"] == ["1 x Anarkali Printed Kurti (M) - ₹1,299"]
    assert any("card ending 4242" in d and "Express" in d for d in a["details"])


async def test_confirmation_summary_cod_fee(make_agent):
    agent, _ = await make_agent(call("add_to_cart", product_id="SR02", size="Free Size"), say("Added"),
                                place(payment_mode="COD"))
    await agent.chat("S", "chiffon saree")
    r = await agent.chat("S", "details, COD")
    assert any("COD fee ₹49" in d for d in r.confirmation["actions"][0]["details"])


async def test_cancel_order_needs_confirmation(make_agent, store_path):
    agent, _ = await make_agent(call("cancel_order", order_id="SB10005", email="ananya@example.com",
                                     reason="Ordered by mistake"),
                                say("Order SB10005 is cancelled; refund initiated."))
    r = await agent.chat("S", "cancel SB10005, ananya@example.com")
    assert r.needs_confirmation and r.confirmation["actions"][0]["title"] == "Cancel order SB10005?"
    assert Store(store_path).get_order("SB10005", email="ananya@example.com")["status"] == "Placed"
    await agent.confirm("S", True)
    assert Store(store_path).get_order("SB10005", email="ananya@example.com")["status"] == "Cancelled"


async def test_decline_answers_every_tool_call(make_agent):
    """OpenAI requires a result for every tool call id, even ones we did not run."""
    multi = AIMessage(content="", tool_calls=[
        {"name": "view_cart", "args": {}, "id": "a1"},
        {"name": "place_order", "args": {**CUST, "payment_mode": "UPI"}, "id": "a2"}])
    agent, llm = await make_agent(call("add_to_cart", product_id="TS01", size="L"), say("ok"), multi, say("Okay."))
    await agent.chat("S", "tee")
    await agent.chat("S", "order it")
    await agent.confirm("S", False)
    tool_msgs = [m for m in llm.calls[-1] if isinstance(m, ToolMessage)][-2:]
    assert {m.tool_call_id for m in tool_msgs} == {"a1", "a2"}


@pytest.mark.parametrize("tool", sorted(CONFIRM_TOOLS))
def test_confirm_tools_are_destructive_or_money(tool):
    assert tool in {"place_order", "cancel_order"}


# =========================================================== memory and limits
async def test_history_per_session(make_agent):
    agent, _ = await make_agent(say("Hi A"), say("Hi B"))
    await agent.chat("A", "hello from A")
    await agent.chat("B", "hello from B")
    a = [m.content for m in await agent.history("A") if isinstance(m, HumanMessage)]
    assert a == ["hello from A"]


async def test_conversation_memory_sent_to_llm(make_agent):
    agent, llm = await make_agent(say("Nice to meet you, Ravi"), say("Your name is Ravi"))
    await agent.chat("S", "I am Ravi")
    await agent.chat("S", "what is my name?")
    sent = [m.content for m in llm.calls[1] if isinstance(m, HumanMessage)]
    assert sent == ["I am Ravi", "what is my name?"]


async def test_runaway_tool_loop_stops_politely(make_agent):
    agent, _ = await make_agent(*[call("view_cart") for _ in range(40)])
    r = await agent.chat("S", "loop")
    assert "stuck" in r.text


async def test_empty_llm_answer_fallback(make_agent):
    agent, _ = await make_agent(say(""))
    assert "try again" in (await agent.chat("S", "hmm")).text


# =========================================================== toolbox and LLM factory
async def test_toolbox_call_needs_session_for_cart(toolbox):
    with pytest.raises(ValueError):
        await toolbox.call("view_cart", {})


async def test_toolbox_unknown_tool(toolbox):
    with pytest.raises(KeyError):
        toolbox.tools(["fly_to_moon"])


async def test_toolbox_unknown_transport():
    with pytest.raises(ValueError):
        await MCPToolbox("pigeon").start()


async def test_toolbox_over_stdio_subprocess(store_path):
    from tests.conftest import ROOT  # noqa: F401
    async with MCPToolbox("stdio", env={"STORE_EXCEL_PATH": str(store_path), "SHOPBOT_TODAY": "2026-12-09"}) as tb:
        r = await tb.call("check_stock", {"product_id": "KI01", "size": "L"})
    assert r["message"] == "In stock"


def test_get_llm_requires_key(monkeypatch):
    import agents.llm as llm_mod
    from app.config import Settings
    monkeypatch.setenv("OPENAI_API_KEY", "")
    with pytest.raises(RuntimeError):
        llm_mod.get_llm()


@pytest.mark.parametrize("role,model", [("agent", "gpt-5.6-terra"), ("router", "gpt-5.6-luna")])
def test_get_llm_models(monkeypatch, role, model):
    import agents.llm as llm_mod
    from app.config import Settings
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-real")
    monkeypatch.setenv("OPENAI_MODEL_AGENT", "gpt-5.6-terra")
    monkeypatch.setenv("OPENAI_MODEL_ROUTER", "gpt-5.6-luna")
    assert llm_mod.get_llm(role).model_name == model
