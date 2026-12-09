"""Step 4b: LangSmith tracing - PII masking, run metadata, feedback (no network needed)."""
import uuid

import pytest

from agents import tracing
from tests.test_step4_order_agent import ScriptedLLM, call, make_agent, say, toolbox  # noqa: F401 (fixtures)


# ---------------------------------------------------------------- PII masking
@pytest.mark.parametrize("raw,expected", [
    ("mail me at ravi.k@example.com", "mail me at <email>"),
    ("call 9876543210", "call <phone>"),
    ("call +91 98765 43210", "call <phone>"),
    ("call +91-9876543210", "call <phone>"),
    ("call 09876543210", "call <phone>"),
    ("card 4111 1111 1111 1111", "card <card>"),
    ("card 4111-1111-1111-1111", "card <card>"),
    ("card 4111111111111111", "card <card>"),
])
def test_mask_pii(raw, expected):
    assert tracing.mask_pii(raw) == expected


@pytest.mark.parametrize("safe", ["Order SB10017", "Total ₹1,077", "PIN 600002", "card ending 4242",
                                  "TKT1002", "size 32", "Delivery 11 Dec - 12 Dec"])
def test_mask_pii_keeps_business_data(safe):
    assert tracing.mask_pii(safe) == safe


def test_mask_pii_nested():
    data = {"messages": [{"content": "ravi@example.com / 9876543210"}], "n": 5}
    assert tracing.mask_pii(data) == {"messages": [{"content": "<email> / <phone>"}], "n": 5}


# ---------------------------------------------------------------- on / off
@pytest.mark.parametrize("flag,key,enabled", [("true", "lsv2_x", True), ("TRUE", "lsv2_x", True),
                                              ("false", "lsv2_x", False), ("true", "", False), ("", "", False)])
def test_tracing_enabled(monkeypatch, flag, key, enabled):
    monkeypatch.setenv("LANGSMITH_TRACING", flag)
    monkeypatch.setenv("LANGSMITH_API_KEY", key)
    assert tracing.tracing_enabled() is enabled


def test_callbacks_off(monkeypatch):
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    assert tracing.callbacks() == []


def test_callbacks_on_use_masking_client(monkeypatch):
    from langchain_core.tracers.langchain import LangChainTracer
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "lsv2_test")
    monkeypatch.setenv("LANGSMITH_PROJECT", "shopbot-test")
    cbs = tracing.callbacks()
    assert len(cbs) == 1 and isinstance(cbs[0], LangChainTracer)
    assert cbs[0].project_name == "shopbot-test"
    assert cbs[0].client is tracing.client()


def test_project_default(monkeypatch):
    monkeypatch.delenv("LANGSMITH_PROJECT", raising=False)
    assert tracing.project_name() == "shopbot"


# ---------------------------------------------------------------- feedback
class FakeClient:
    def __init__(self, fail=False):
        self.sent, self.fail = [], fail

    def create_feedback(self, **kw):
        if self.fail:
            raise RuntimeError("network down")
        self.sent.append(kw)


@pytest.fixture
def tracing_on(monkeypatch):
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "lsv2_test")
    fake = FakeClient()
    monkeypatch.setattr(tracing, "client", lambda: fake)
    return fake


def test_feedback_off_returns_false(monkeypatch):
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    assert tracing.send_feedback(str(uuid.uuid4()), 1.0) is False


def test_feedback_needs_run_id(tracing_on):
    assert tracing.send_feedback(None, 1.0) is False and tracing_on.sent == []


def test_feedback_sent_with_masked_comment(tracing_on):
    rid = str(uuid.uuid4())
    assert tracing.send_feedback(rid, 0.0, "wrong, my email is a@b.com") is True
    sent = tracing_on.sent[0]
    assert sent["run_id"] == rid and sent["score"] == 0.0 and sent["key"] == "user_rating"
    assert sent["comment"] == "wrong, my email is <email>"


def test_feedback_never_raises(monkeypatch):
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "lsv2_test")
    monkeypatch.setattr(tracing, "client", lambda: FakeClient(fail=True))
    assert tracing.send_feedback(str(uuid.uuid4()), 1.0) is False


# ---------------------------------------------------------------- agent integration
async def test_each_reply_has_unique_run_id(make_agent):
    agent, _ = await make_agent(say("Hi"), say("Hello again"))
    a = await agent.chat("s", "hi")
    b = await agent.chat("s", "hi again")
    assert a.run_id and b.run_id and a.run_id != b.run_id
    uuid.UUID(a.run_id)


async def test_run_config_has_names_tags_metadata(make_agent):
    agent, _ = await make_agent()
    cfg = agent._config("sess-42", "11111111-1111-1111-1111-111111111111")
    assert cfg["run_name"] == "ShopBot Order Agent"
    assert "order-agent" in cfg["tags"]
    assert cfg["metadata"]["session_id"] == "sess-42"
    assert cfg["configurable"]["thread_id"] == "order-agent:sess-42"


async def test_state_lookups_are_not_traced(make_agent):
    agent, _ = await make_agent()
    assert "callbacks" not in agent._config("s") and "run_id" not in agent._config("s")


async def test_confirmation_reply_has_run_id(make_agent):
    agent, _ = await make_agent(call("cancel_order", order_id="SB10005", email="ananya@example.com"))
    r = await agent.chat("s", "cancel SB10005")
    assert r.needs_confirmation and r.run_id


async def test_agent_feedback(make_agent, tracing_on):
    agent, _ = await make_agent(say("Here you go"))
    reply = await agent.chat("s", "hi")
    assert agent.feedback(reply, good=True) is True
    assert tracing_on.sent[0]["run_id"] == reply.run_id and tracing_on.sent[0]["score"] == 1.0


async def test_agent_runs_with_tracing_callbacks(make_agent, monkeypatch):
    """With tracing on, a turn still works (the tracer is attached; uploads happen in background)."""
    from langchain_core.callbacks import BaseCallbackHandler

    seen = []

    class Spy(BaseCallbackHandler):
        def on_chat_model_start(self, serialized, messages, **kw):
            seen.append(kw.get("metadata", {}))

    monkeypatch.setattr(tracing, "callbacks", lambda: [Spy()])
    agent, _ = await make_agent(say("ok"))
    await agent.chat("sess-7", "hi")
    assert seen and seen[0]["session_id"] == "sess-7" and seen[0]["agent"] == "order-agent"


# ---------------------------------------------------------------- setup check
def test_check_setup_langsmith_off(monkeypatch, capsys):
    from tests.test_step1_setup import check_setup
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    check_setup.check_langsmith(online=False)
    assert "tracing off" in capsys.readouterr().out


def test_check_setup_langsmith_missing_key(monkeypatch, capsys):
    from tests.test_step1_setup import check_setup
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "")
    check_setup.check_langsmith(online=False)
    assert "[FAIL]" in capsys.readouterr().out
