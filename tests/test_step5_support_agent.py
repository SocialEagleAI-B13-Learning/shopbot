"""Step 5: Support agent (grounded FAQ answers + escalation), tested with a scripted fake LLM."""
import json

import pytest

import mcp_server.server as srv
from agents.base import BaseAgent
from agents.mcp_bridge import MCPToolbox
from agents.order_agent import OrderAgent
from agents.support_agent import SUPPORT_TOOLS, SupportAgent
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
def support(toolbox):
    async def _make(*script):
        llm = ScriptedLLM(script=list(script), calls=[])
        return await SupportAgent(llm=llm, toolbox=toolbox).start(), llm
    return _make


# --------------------------------------------------------------- setup
async def test_support_tools(support):
    _, llm = await support()
    assert [t.name for t in llm.bound_tools] == SUPPORT_TOOLS
    assert "place_order" not in SUPPORT_TOOLS and "cancel_order" not in SUPPORT_TOOLS


async def test_support_prompt(support):
    agent, llm = await support(say("Hello!"))
    await agent.chat("s", "hi")
    prompt = llm.calls[0][0].content
    for phrase in ["search_faq", "NEVER guess", "Source:", "create_support_ticket", "15 minutes",
                   "Tamil", "Hindi", "full card numbers"]:
        assert phrase in prompt


def test_agent_names():
    assert SupportAgent.AGENT_NAME == "support-agent" and SupportAgent.CONFIRM_TOOLS == set()


# --------------------------------------------------------------- grounded answers
async def test_grounded_answer_returns_sources(support):
    agent, llm = await support(call("search_faq", query="return policy"),
                               say("You can return within 7 days of delivery.\nSource: Returns and Exchanges"))
    r = await agent.chat("s", "what's your return policy?")
    assert r.tools_used == ["search_faq"] and r.agent == "support-agent"
    assert "Returns and Exchanges > What is your return policy?" in r.sources
    passages = json.loads(llm.calls[1][-1].content)
    assert passages["answer_found"] and "7 days" in passages["results"][0]["text"]


async def test_unknown_question_reaches_llm_as_not_found(support):
    agent, llm = await support(call("search_faq", query="do you sell laptops"),
                               say("I don't have that information. Shall I connect you with our team?"))
    r = await agent.chat("s", "do you sell laptops?")
    seen = json.loads(llm.calls[1][-1].content)
    assert seen["answer_found"] is False and "support team" in seen["message"]
    assert r.sources == []


async def test_exact_numbers_from_policies(support):
    agent, llm = await support(call("get_store_policies", topic="payment"), say("COD up to ₹5,000."))
    await agent.chat("s", "COD limit?")
    assert json.loads(llm.calls[1][-1].content)["policies"]["payment"]["cod"]["max_order_value"] == 5000


# --------------------------------------------------------------- escalation
async def test_escalation_creates_ticket_without_pause(support, store_path):
    agent, _ = await support(
        call("create_support_ticket", message="Customer received a torn saree in order SB10001.",
             category="Escalation", email="priya@example.com", name="Priya Raman", order_id="SB10001",
             priority="High", channel="Live chat"),
        say("I'm so sorry! Ticket TKT1002 is created - an agent will join within 15 minutes."))
    r = await agent.chat("s", "my saree arrived torn, I want to talk to a person. Priya, priya@example.com, SB10001")
    assert not r.needs_confirmation and r.events[0]["ok"]
    t = Store(store_path).get_ticket("TKT1002")
    assert (t["category"], t["priority"], t["channel"], t["status"]) == ("Escalation", "High", "Live chat", "Open")
    assert t["session_id"] == "s"                      # session injected, never typed by the LLM


async def test_ticket_status_lookup(support):
    agent, llm = await support(call("get_ticket_status", ticket_id="TKT1001"), say("It's resolved."))
    await agent.chat("s", "status of TKT1001?")
    assert json.loads(llm.calls[1][-1].content)["status"] == "Resolved"


async def test_order_status_needs_verification(support):
    agent, llm = await support(call("get_order_status", order_id="SB10002", email="stranger@example.com"),
                               say("Please confirm the email used for the order."))
    await agent.chat("s", "where is SB10002")
    assert json.loads(llm.calls[1][-1].content)["error"] == "verification_failed"


# --------------------------------------------------------------- shared base behaviour
async def test_order_and_support_histories_are_separate(support, toolbox):
    s_agent, _ = await support(say("support reply"))
    o_agent = await OrderAgent(llm=ScriptedLLM(script=[say("order reply")], calls=[]), toolbox=toolbox).start()
    await s_agent.chat("same-session", "hi support")
    await o_agent.chat("same-session", "hi orders")
    assert [m.content for m in await s_agent.history("same-session")] == ["hi support", "support reply"]
    assert [m.content for m in await o_agent.history("same-session")] == ["hi orders", "order reply"]


async def test_base_agent_requires_prompt(toolbox):
    class NoPrompt(BaseAgent):
        TOOLS = ["search_faq"]

    agent = await NoPrompt(llm=ScriptedLLM(script=[say("x")], calls=[]), toolbox=toolbox).start()
    with pytest.raises(NotImplementedError):
        await agent.chat("s", "hi")


async def test_base_agent_default_confirmation(toolbox):
    class CarefulSupport(SupportAgent):
        CONFIRM_TOOLS = {"create_support_ticket"}

    llm = ScriptedLLM(script=[call("create_support_ticket", message="help"), say("Done")], calls=[])
    agent = await CarefulSupport(llm=llm, toolbox=toolbox).start()
    r = await agent.chat("s", "raise a ticket")
    assert r.needs_confirmation and "create_support_ticket" in r.text
    assert (await agent.confirm("s", True)).text == "Done"


async def test_support_reply_has_run_id(support):
    agent, _ = await support(say("hi"))
    r = await agent.chat("s", "hello")
    assert r.run_id and r.agent == "support-agent"
