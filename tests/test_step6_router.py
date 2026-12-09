"""Step 6: intent routing - language detection, keyword rules (en/ta/hi), LLM router with fallback."""
import pytest

from agents.router import (INTENT_TO_AGENT, ROUTER_PROMPT, LLMClassifier, RouteDecision, RuleClassifier,
                           detect_language, menu_choice)

rc = RuleClassifier()


# ------------------------------------------------------------------ language
@pytest.mark.parametrize("text,lang", [
    ("hello", "en"), ("where is my order", "en"), ("வணக்கம்", "ta"), ("எனக்கு சேலை வேணும்", "ta"),
    ("नमस्ते", "hi"), ("मुझे साड़ी चाहिए", "hi"), ("enakku oru saree venum", "ta"), ("vanakkam", "ta"),
    ("mujhe kurti chahiye", "hi"), ("kya price hai", "hi"), ("SB10002 status pls", "en"),
    ("order eppo varum", "ta"), ("mera order kab aayega", "hi"),
])
def test_detect_language(text, lang):
    assert detect_language(text) == lang


# ------------------------------------------------------------------ menu choices
@pytest.mark.parametrize("text,intent", [
    ("1", "new_order"), ("1.", "new_order"), ("New order", "new_order"), ("புதிய ஆர்டர்", "new_order"),
    ("नया ऑर्डर", "new_order"), ("2", "existing_order"), ("existing order", "existing_order"),
    ("पुराना ऑर्डर", "existing_order"), ("3", "faq"), ("ask a question", "faq"), ("கேள்வி", "faq"),
    ("सवाल", "faq"), ("hello", None), ("12", None), ("new order for 2 black tees", None),
])
def test_menu_choice(text, intent):
    assert menu_choice(text) == intent


# ------------------------------------------------------------------ rules
CASES = [
    # greetings
    ("hi", None, "greeting"), ("Hello!", None, "greeting"), ("hey there", None, "greeting"),
    ("good morning", None, "greeting"), ("Vanakkam!", None, "greeting"), ("வணக்கம்", None, "greeting"),
    ("नमस्ते", None, "greeting"), ("namaste", None, "greeting"),
    # human handoff
    ("I want to talk to a real person", None, "human_handoff"), ("connect me to an agent", None, "human_handoff"),
    ("customer care number?", None, "human_handoff"), ("I want to raise a complaint", None, "human_handoff"),
    ("I'm not happy with this service", None, "human_handoff"), ("let me speak to your manager", None, "human_handoff"),
    ("மனிதரிடம் பேச வேண்டும்", None, "human_handoff"), ("ஒரு மனிதருடன் பேசணும்", None, "human_handoff"),
    ("யாரிடமாவது பேச வேண்டும்", None, "human_handoff"), ("मुझे किसी इंसान से बात करनी है", None, "human_handoff"),
    ("मेरी शिकायत है", None, "human_handoff"),
    # existing orders
    ("Where is my order SB10002?", None, "existing_order"), ("SB10005", None, "existing_order"),
    ("status of sb-10003", None, "existing_order"), ("cancel my order", None, "existing_order"),
    ("track my parcel", None, "existing_order"), ("I want to return the kurti", None, "existing_order"),
    ("my order hasn't arrived and it's been 10 days", None, "existing_order"),
    ("I want to exchange my jeans for size 32", None, "existing_order"), ("list my orders", None, "existing_order"),
    ("என் ஆர்டர் எங்க இருக்கு?", None, "existing_order"), ("मेरा ऑर्डर कहाँ है?", None, "existing_order"),
    ("mera order kahan hai", None, "existing_order"),
    # faq
    ("what is your return policy", None, "faq"), ("how long do refunds take", None, "faq"),
    ("do you deliver to Ooty", None, "faq"), ("can I pay cash on delivery", None, "faq"),
    ("is COD available", None, "faq"), ("shipping charges?", None, "faq"), ("how do I wash a silk saree", None, "faq"),
    ("will you ask for my OTP", None, "faq"), ("what are the payment methods", None, "faq"),
    ("ரீஃபண்ட் எத்தனை நாள் ஆகும்?", None, "faq"), ("रिफंड कितने दिन में आता है?", None, "faq"),
    ("क्या कैश ऑन डिलीवरी है?", None, "faq"),
    # new orders / shopping
    ("show me black t-shirts", None, "new_order"), ("I need a saree for a wedding", None, "new_order"),
    ("2 black tees size L", None, "new_order"), ("add to cart", None, "new_order"), ("view my cart", None, "new_order"),
    ("outfit for diwali under 3000", None, "new_order"), ("do you have kurtis in size XL", None, "new_order"),
    ("recommend something to go with jeans", None, "new_order"), ("running shoes", None, "new_order"),
    ("எனக்கு சேலை வேணும்", None, "new_order"), ("मुझे लाल साड़ी चाहिए", None, "new_order"),
    ("enakku oru saree venum", None, "new_order"), ("mujhe kurti chahiye", None, "new_order"),
    # follow-ups (only when an agent is active)
    ("L", "order", "follow_up"), ("32", "order", "follow_up"), ("priya@example.com", "order", "follow_up"),
    ("9876543210", "support", "follow_up"), ("12 Anna Salai, Chennai 600002, UPI", "order", "follow_up"),
    ("the second one", "order", "follow_up"), ("okay", "support", "follow_up"),
    # off topic / unclear
    ("what's the weather today", None, "off_topic"), ("tell me a joke", None, "off_topic"),
    ("who won the cricket match", None, "off_topic"), ("write python code", None, "off_topic"),
    ("asdfgh", None, "unclear"), ("ok", None, "unclear"), ("", None, "unclear"), ("L", None, "unclear"),
]


@pytest.mark.parametrize("text,active,intent", CASES)
def test_rule_classifier(text, active, intent):
    assert rc.classify(text, active).intent == intent


def test_rules_accuracy_summary():
    correct = sum(rc.classify(t, a).intent == i for t, a, i in CASES)
    assert correct == len(CASES)


@pytest.mark.parametrize("text", ["hi", "SB10002 status", "talk to a human"])
def test_strong_rules_are_confident(text):
    assert rc.classify(text).confidence >= 0.9


def test_language_in_decision():
    assert rc.classify("मेरा ऑर्डर कहाँ है?").language == "hi"
    assert rc.classify("என் ஆர்டர் எங்க இருக்கு?").language == "ta"


@pytest.mark.parametrize("intent,agent", [("new_order", "order"), ("existing_order", "order"), ("faq", "support"),
                                          ("human_handoff", "support"), ("greeting", None), ("unclear", None)])
def test_intent_to_agent(intent, agent):
    assert INTENT_TO_AGENT[intent] == agent


# ------------------------------------------------------------------ LLM router
class FakeStructured:
    def __init__(self, result=None, error=None):
        self.result, self.error, self.seen = result, error, []

    async def ainvoke(self, messages):
        self.seen.append(messages)
        if self.error:
            raise self.error
        return self.result


class FakeRouterLLM:
    def __init__(self, structured):
        self.structured = structured

    def with_structured_output(self, schema):
        assert schema is RouteDecision
        return self.structured


async def test_llm_classifier_uses_model():
    s = FakeStructured(RouteDecision(intent="faq", language="en", confidence=0.8))
    d = await LLMClassifier(FakeRouterLLM(s)).aclassify("what about returns", "order", "Which size?")
    assert d.intent == "faq"
    system = s.seen[0][0][1]
    assert "Active agent: order" in system and "Which size?" in system


async def test_llm_classifier_accepts_dict():
    s = FakeStructured({"intent": "new_order", "language": "hi", "confidence": 0.9, "reason": "x"})
    assert (await LLMClassifier(FakeRouterLLM(s)).aclassify("kurti dikhao")).language == "hi"


async def test_llm_follow_up_without_active_agent_becomes_unclear():
    s = FakeStructured(RouteDecision(intent="follow_up"))
    assert (await LLMClassifier(FakeRouterLLM(s)).aclassify("yes")).intent == "unclear"


async def test_llm_failure_falls_back_to_rules():
    s = FakeStructured(error=ConnectionError("openai down"))
    d = await LLMClassifier(FakeRouterLLM(s)).aclassify("where is my order SB10002")
    assert d.intent == "existing_order" and d.confidence >= 0.9


def test_router_prompt_lists_all_intents():
    for intent in ["new_order", "existing_order", "faq", "human_handoff", "greeting", "follow_up", "off_topic", "unclear"]:
        assert intent in ROUTER_PROMPT
