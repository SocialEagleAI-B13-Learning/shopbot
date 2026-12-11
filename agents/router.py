"""Intent routing for the Manager agent.

Two classifiers with the same output (RouteDecision):
  RuleClassifier - instant keyword/regex rules in English, Tamil, Hindi (+ Tanglish/Hinglish). Free.
  LLMClassifier  - GPT-5.6 Luna with structured output, sees the recent conversation. Falls back to
                   the rules if the API fails, so routing never breaks.
"""
from __future__ import annotations

import logging
import re
from typing import Literal

from pydantic import BaseModel, Field

from app.i18n import english_terms, normalize_digits, to_english

log = logging.getLogger("shopbot.router")

Intent = Literal["new_order", "existing_order", "faq", "human_handoff", "greeting", "follow_up",
                 "off_topic", "unclear"]
Language = Literal["en", "ta", "hi"]

# Which agent handles each intent (None = the Manager answers itself)
INTENT_TO_AGENT: dict[str, str | None] = {
    "new_order": "order", "existing_order": "order", "faq": "support", "human_handoff": "support",
    "greeting": None, "off_topic": None, "unclear": None, "follow_up": None,
}


class RouteDecision(BaseModel):
    intent: Intent = Field(description="What the customer wants")
    language: Language = Field(default="en", description="Language to reply in: en, ta (Tamil) or hi (Hindi)")
    confidence: float = Field(default=0.5, ge=0, le=1)
    reason: str = Field(default="", description="One short phrase explaining the choice")


# =============================================================================== language
TAMIL = re.compile(r"[஀-௿]")
DEVANAGARI = re.compile(r"[ऀ-ॿ]")
TANGLISH = {"vanakkam", "enna", "enaku", "enakku", "venum", "vendum", "pannunga", "panna", "irukku", "iruku",
            "eppo", "epdi", "evlo", "sollunga", "romba", "nandri", "illa", "aama", "kudunga", "anupunga", "da",
            "karuppu", "vellai", "sivappu", "sigappu", "neelam", "pachai", "manjal", "selai", "pudavai", "pattu",
            "kammal", "jimikki", "cheruppu", "seruppu", "kalyanam", "sattai", "kaatunga", "kaattunga", "thiruppi",
            "kizhinja", "enga", "irukku", "panam", "kaasu", "pudhu", "puthu", "ponnu", "kuzhandhai", "aangal"}
HINGLISH = {"namaste", "mujhe", "chahiye", "kya", "hai", "kab", "kaise", "kitna", "kitne", "mera", "meri",
            "nahi", "haan", "bhai", "aapka", "karna", "karo", "dikhao", "batao", "paisa", "dhanyavad",
            "kaala", "kaali", "laal", "safed", "neela", "neeli", "peela", "gulabi", "shaadi", "joote", "ghadi",
            "ladki", "ladkiyon", "ladke", "wapas", "vapas", "kahan", "kitne", "chahiye", "galat", "kharab", "phata"}


def detect_language(text: str) -> str:
    if TAMIL.search(text):
        return "ta"
    if DEVANAGARI.search(text):
        return "hi"
    words = set(re.findall(r"[a-z]+", text.lower()))
    if len(words & TANGLISH) >= 1 and len(words & TANGLISH) >= len(words & HINGLISH):
        return "ta"
    if words & HINGLISH:
        return "hi"
    return "en"


# =============================================================================== rules
# English words from app.i18n.GLOSSARY that settle the intent when the patterns below don't match
POLICY_TERMS = {"refund", "return", "exchange", "cancel", "delivery", "shipping", "charges", "fee", "free", "payment",
                "cod", "upi", "size", "wash", "care", "privacy", "otp", "invoice", "bill", "contact"}
PRODUCT_TERMS = {"saree", "kurti", "kurta", "shirt", "tshirt", "jean", "dress", "top", "jacket", "shoe", "chappal",
                 "sandal", "footwear", "jhumka", "watch", "bag", "innerwear", "sock"}


def _any(text: str, patterns: list[str]) -> bool:
    return any(re.search(p, text) for p in patterns)


ORDER_ID = re.compile(r"\bSB\s?-?\d{5}\b", re.I)
PRODUCT_ID = re.compile(r"\b(SR|KI|KT|SH|TS|JN|DR|ES|JK|KD|FW|AC|IN|SK|TP)\d{2}\b")
HUMAN = [r"\b(talk|speak|chat|connect)\b.{0,20}\b(human|person|agent|someone|executive|representative|staff)\b",
         r"\breal (person|human)\b", r"\bcustomer (care|service|support)\b(?!\s*(hours|timings?|time))",
         r"\bcomplain", r"\bcomplaint\b",
         r"\bmanager\b", r"\bnot (happy|satisfied)\b", r"\bescalat", r"\bhuman\b",
         r"மனிதர", r"ஏஜென்ட்", r"புகார்", r"கஸ்டமர் கேர்", r"ஆளிடம் பேச", r"ஆளுடன் பேச", r"யாரிடமாவது பேச",
         r"इंसान", r"शिकायत", r"कस्टमर केयर", r"किसी से बात", r"एजेंट",
         r"மேனேஜர", r"मैनेजर", r"\b(insaan|aadmi|banda) se baat\b", r"\baal kitta pes", r"\bsupport agent\b"]
EXISTING = [r"\bmy order\b", r"\btrack", r"\bwhere is (my|the)\b", r"\border status\b", r"\bstatus of\b",
            r"\bcancel\b", r"\bwhen will (it|my)\b", r"\bnot (received|delivered|arrived)\b",
            r"\breturn (my|the|this|it)\b", r"\bexchange (my|the|this|it)\b", r"\bi want to (return|exchange)\b",
            r"\bdelivered\b", r"\brefund status\b", r"\bmy (previous|last|recent) order", r"\blist my orders\b",
            r"ஆர்டர் (எங்க|எப்போ|ஸ்டேட்டஸ்)", r"என் ஆர்டர்", r"கேன்சல்", r"ரிட்டர்ன்",
            r"मेरा ऑर्डर", r"ऑर्डर कहाँ", r"कैंसल", r"रिटर्न करना", r"\bmera order\b", r"\border kahan\b",
            r"\b(all|show|list) (of )?my orders\b", r"\bmy orders\b", r"\bella orders\b"]
NEW_ORDER = [r"\b(buy|purchase|shop for|looking for|show me|i want|i need|need a|want a|want to buy|order (a|an|some|\d))\b",
             r"\badd (it |this |that |one |\d )?to (my )?cart\b", r"\b(my )?cart\b", r"\bcheckout\b",
             r"\b(price of|in stock|available in size|do you have)\b",
             r"\b(t-?shirts?|tees?|shirts?|jeans|kurtas?|kurtis?|sarees?|saris?|dress(es)?|tops?|jackets?|shoes|sandals|chappals?|watch|bag|jhumkas?|earrings|frock|sneakers)\b",
             r"\b(outfit|wear|recommend|suggest|match(es|ing)? with|goes with|wedding|diwali|pongal|party|festive)\b",
             r"\b(watches|handbags?|gifts?|gift ideas?|office wear)\b", r"பரிசு", r"गिफ्ट", r"उपहार", r"உடை", r"कपड़े",
             r"வேணும்", r"வாங்க", r"சேலை", r"புடவை", r"குர்தி", r"சட்டை", r"காட்டு",
             r"चाहिए", r"खरीद", r"साड़ी", r"कुर्ती", r"कुर्ता", r"शर्ट", r"दिखाओ", r"\bchahiye\b", r"\bdikhao\b"]
FAQ = [r"\bpolicy\b", r"\bhow (long|much|many|do|does|can|to)\b", r"\bdo you (deliver|ship|accept|offer|have a|support)\b",
       r"\b(shipping|delivery) (charges?|fee|cost|time)\b", r"\bcod\b", r"\bcash on delivery\b", r"\bpayment (methods?|options?)\b",
       r"\brefunds?\b", r"\bsize (chart|guide)\b", r"\bwash\b", r"\botp\b", r"\bcvv\b", r"\bsupport hours\b",
       r"\bwhat is your\b", r"\bis it safe\b", r"\bemi\b", r"\bgst\b", r"\binvoice\b", r"\bprivacy\b", r"\bgenuine\b",
       r"\bticket\b", r"\bwhich (items|languages)\b", r"\bcan i (pay|return|exchange|cancel|change)\b",
       r"எத்தனை நாள்", r"எப்படி", r"பாலிசி", r"ரீஃபண்ட்",
       r"कितने दिन", r"कैसे", r"पॉलिसी", r"रिफंड", r"कैश ऑन डिलीवरी", r"\bkitne din\b", r"\bkaise\b",
       r"\b(free shipping|shipping free|express delivery|minimum order|return pickup|pickup fee|support (timing|time)|"
       r"timings?)\b", r"\bwhich cities\b", r"\bwhat if\b", r"\b(cannot|can't|can not) be returned\b",
       r"\bnon.?returnable\b", r"\b(return|exchange|cancel)\b.{0,25}\b(mudiyuma|mudiyaadhu|sakte|after|policy)\b",
       r"\bdays? (return|to return|to exchange)\b", r"நேரம்", r"समय", r"குறைந்தபட்ச", r"कम से कम", r"\bkitne piece\b",
       r"எத்தனை வாங்க", r"कितने पीस", r"\bethana vaanga", r"\bendha (items|cities)\b", r"\bkaun se (items|shehron)\b"]
GREETING = re.compile(r"^\s*(hi+|hello+|hey+|hai|hola|good (morning|afternoon|evening)|vanakkam|namaste|namaskar|"
                      r"வணக்கம்|नमस्ते|नमस्कार)\s*[!.,]*\s*(shopbot|there|bot|ji|जी|sir|madam)?\s*[!.]*\s*$", re.I)
OFF_TOPIC = [r"\b(weather|cricket|football|movie|song|poem|joke|recipe|bitcoin|stock market|election|"
             r"homework|python|javascript|code|capital of|prime minister|news)\b"]
DETAILS = [r"[\w.+-]+@[\w-]+\.[\w.]+", r"(?<!\d)[6-9]\d{9}(?!\d)", r"(?<!\d)[1-9]\d{5}(?!\d)",
           r"^\s*(xs|s|m|l|xl|xxl|\d{2}|uk\s?\d+|free size|one size)\s*$", r"^\s*\d{1,2}\s*$",
           r"\b(upi|card|cod|net ?banking)\b", r"\b(street|road|nagar|colony|apartment|flat|main)\b"]

MENU_CHOICES = {
    "new_order": {"1", "1.", "new order", "new", "place order", "place a new order", "buy", "shop", "shopping",
                  "புதிய ஆர்டர்", "नया ऑर्डर"},
    "existing_order": {"2", "2.", "existing order", "existing", "old order", "my orders", "track order",
                       "check an existing order", "ஏற்கனவே உள்ள ஆர்டர்", "पुराना ऑर्डर"},
    "faq": {"3", "3.", "question", "enquiry", "inquiry", "help", "ask a question", "ask a question or get help",
            "faq", "கேள்வி", "சந்தேகம்", "सवाल", "मदद"},
}


def menu_choice(text: str) -> str | None:
    t = re.sub(r"[^\w\s஀-௿ऀ-ॿ.]", "", text.strip().lower()).strip()
    for intent, words in MENU_CHOICES.items():
        if t in words:
            return intent
    return None


class RuleClassifier:
    name = "rules"

    def classify(self, text: str, active_agent: str | None = None, last_bot: str = "") -> RouteDecision:
        t = normalize_digits(text.strip())
        lang = detect_language(t)
        low = to_english(t).lower()         # + English meaning of Tamil/Hindi words: "ரீஃபண்ட்" -> "refund"

        def d(intent: str, conf: float, reason: str) -> RouteDecision:
            return RouteDecision(intent=intent, language=lang, confidence=conf, reason=reason)

        if not t:
            return d("unclear", 1.0, "empty message")
        if GREETING.match(t):
            return d("greeting", 0.95, "greeting")
        if _any(low, HUMAN) or _any(t, HUMAN):
            return d("human_handoff", 0.95, "asked for a person / complaint")
        if ORDER_ID.search(t):
            return d("existing_order", 0.9, "mentions an order ID")
        terms = set(english_terms(t))
        if PRODUCT_ID.search(t) and not _any(low, FAQ):   # "KI02 vilai evlo?", "Is DR01 available in S?"
            return d("new_order", 0.8, "asks about a catalogue item")
        if re.search(r"\bwhat if\b|\bif (my|the) (item|order)\b|வந்தால்|आए तो|aaye to|vandha enna", low):
            return d("faq", 0.7, "asks what happens if...")
        if re.search(r"\b(damaged|defective|torn|broken)\b", low):
            return d("existing_order", 0.7, "problem with an item received")
        existing, faq, new = _any(low, EXISTING) or _any(t, EXISTING), _any(low, FAQ) or _any(t, FAQ), \
            _any(low, NEW_ORDER) or _any(t, NEW_ORDER)
        if existing and not (faq and not re.search(r"\bmy\b|என்|मेरा|mera", low)):
            return d("existing_order", 0.75, "about an order already placed")
        if faq and not new:
            return d("faq", 0.75, "policy / how-to question")
        if new and not faq:
            return d("new_order", 0.75, "wants to shop")
        if faq and new:
            return d("faq" if re.search(r"\b(how|policy|do you|can i|what is)\b", low) else "new_order", 0.55,
                     "mixed shopping + policy words")
        if terms & POLICY_TERMS:              # "साइज़ चार्ट", "सामान वापस कर सकते हैं?"
            return d("faq", 0.6, "policy words (translated)")
        if terms & PRODUCT_TERMS:             # "पैंट", "ஜிமிக்கி"
            return d("new_order", 0.6, "product words (translated)")
        if active_agent and _any(low, DETAILS):
            return d("follow_up", 0.8, "looks like details for the current conversation")
        if _any(low, OFF_TOPIC):
            return d("off_topic", 0.8, "not about shopping")
        if active_agent:
            return d("follow_up", 0.5, "continuing the current conversation")
        return d("unclear", 0.4, "no clear intent")


# =============================================================================== LLM
ROUTER_PROMPT = """You route messages for ShopBot, an Indian fashion store chatbot. Pick ONE intent:
- new_order: wants to buy, browse products, check stock/size/price, cart, outfit ideas or recommendations
- existing_order: about an order already placed - track, status, delivery date, cancel, return, exchange
- faq: general policy or how-to question (shipping, refunds, COD, payments, sizes, care, privacy, support hours)
- human_handoff: wants a human/agent/customer care, is angry, or has a complaint (damaged item, payment problem)
- greeting: only a greeting
- follow_up: continues the current conversation (answers the assistant's question, gives size/address/email,
  says yes/no, "the second one") - only when an agent is active
- off_topic: unrelated to shopping at ShopBot
- unclear: you cannot tell
language: the customer's language - "ta" for Tamil or Tanglish, "hi" for Hindi or Hinglish, otherwise "en".

Active agent: {active}
Assistant's last message: {last_bot}
"""


class LLMClassifier:
    name = "llm"

    def __init__(self, llm, fallback: RuleClassifier | None = None):
        self.fallback = fallback or RuleClassifier()
        from agents.llm import with_schema
        self.structured = with_schema(llm, RouteDecision)

    async def aclassify(self, text: str, active_agent: str | None = None, last_bot: str = "") -> RouteDecision:
        try:
            decision = await self.structured.ainvoke([
                ("system", ROUTER_PROMPT.format(active=active_agent or "none", last_bot=(last_bot or "none")[:500])),
                ("human", text)])
            if isinstance(decision, dict):
                decision = RouteDecision(**decision)
            if decision.intent == "follow_up" and not active_agent:
                decision.intent = "unclear"
            return decision
        except Exception as exc:  # noqa: BLE001 - routing must never fail
            log.warning("LLM router failed (%s) - using rules", exc)
            return self.fallback.classify(text, active_agent, last_bot)
