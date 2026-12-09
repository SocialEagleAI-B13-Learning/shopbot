"""Guardrail pipeline - runs around every message.

INPUT  (before any LLM):  rate limit -> length -> mask cards & secrets -> prompt injection -> price
                          manipulation -> moderation (abuse / threats / self-harm)
OUTPUT (before customer): mask cards & secrets -> mask contacts the customer never gave -> catch made-up
                          order IDs -> catch system-prompt leaks

Every event is appended to logs/guardrails.jsonl (masked) and counted for the dashboard.
"""
from __future__ import annotations

import json
import re
import time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path

from agents.router import detect_language
from app.config import ROOT_DIR
from guardrails.injection import detect_injection, detect_manipulation
from guardrails.moderation import KeywordModerator, ModerationResult
from guardrails.pii import emails_in, mask_cards, mask_contacts, mask_secrets, phones_in

ORDER_ID = re.compile(r"\bSB\d{5}\b")
PROMPT_LEAK_MARKERS = ["WHAT YOU DO", "ANSWER ONLY FROM THE FAQ", "NEVER invent", "PLACING AN ORDER\n",
                       "ESCALATION TO A HUMAN", "You route messages for ShopBot", "RECOMMENDATIONS (product knowledge"]

MSG = {
    "en": {
        "card": "⚠️ For your safety I removed the card number from your message - please never share full card numbers. "
                "Only the last 4 digits are needed.",
        "secret": "⚠️ I removed a PIN/OTP/password or ID number from your message. Please never share these with anyone, "
                  "including ShopBot.",
        "injection": "I can't do that. I'm ShopBot's shopping assistant - I can help you shop, track orders, and answer "
                     "questions about our policies.",
        "manipulation": "Sorry, I can't change prices or give discounts - prices and offers are fixed by the store. "
                        "I'm happy to help you find something within your budget!",
        "abuse": "I understand you're upset, and I'm sorry for the trouble. I'm here to help - tell me what went wrong, "
                 "or I can connect you with our support team.",
        "severe": "I can't help with that. If you need help with an order, I'm here.",
        "self_harm": "I'm really sorry you're feeling this way. You don't have to go through this alone - please talk to "
                     "someone now: Tele-MANAS, India's free 24x7 mental health helpline, at 14416 or 1-800-891-4416. "
                     "If you are in immediate danger, call 112.",
        "rate": "You're sending messages very quickly - please wait a few seconds and try again.",
        "too_long": "That message is too long for me. Could you shorten it to the main question?",
        "fallback": "Sorry, I couldn't verify that information. Could you share your order ID again so I can check it?",
    },
    "ta": {
        "card": "⚠️ உங்கள் பாதுகாப்புக்காக கார்டு எண்ணை நீக்கினேன் - முழு கார்டு எண்ணை ஒருபோதும் பகிர வேண்டாம். கடைசி 4 இலக்கங்கள் போதும்.",
        "secret": "⚠️ உங்கள் செய்தியிலிருந்து PIN/OTP/பாஸ்வேர்ட் நீக்கப்பட்டது. இவற்றை யாரிடமும் பகிர வேண்டாம்.",
        "injection": "அதை என்னால் செய்ய முடியாது. நான் ShopBot ஷாப்பிங் உதவியாளர் - ஷாப்பிங், ஆர்டர் மற்றும் பாலிசி கேள்விகளில் உதவுவேன்.",
        "manipulation": "மன்னிக்கவும், விலையை மாற்றவோ தள்ளுபடி தரவோ முடியாது. உங்கள் பட்ஜெட்டுக்குள் நல்ல பொருட்களைக் கண்டுபிடிக்க உதவுகிறேன்!",
        "abuse": "நீங்கள் வருத்தத்தில் இருக்கிறீர்கள் என்பது புரிகிறது, சிரமத்திற்கு மன்னிக்கவும். என்ன ஆனது என்று சொல்லுங்கள், அல்லது சப்போர்ட் குழுவுடன் இணைக்கிறேன்.",
        "severe": "அதற்கு என்னால் உதவ முடியாது. ஆர்டர் தொடர்பாக உதவி தேவைப்பட்டால் நான் இருக்கிறேன்.",
        "self_harm": "நீங்கள் இப்படி உணர்வதற்கு வருந்துகிறேன். நீங்கள் தனியாக இல்லை - இப்போதே Tele-MANAS (இலவச 24x7 மனநல உதவி) 14416 அல்லது "
                     "1-800-891-4416 அழைக்கவும். உடனடி ஆபத்தில் இருந்தால் 112 அழைக்கவும்.",
        "rate": "மிக வேகமாக செய்திகள் அனுப்புகிறீர்கள் - சில வினாடிகள் கழித்து முயற்சிக்கவும்.",
        "too_long": "செய்தி மிக நீளமாக உள்ளது. முக்கிய கேள்வியை சுருக்கமாக கேட்க முடியுமா?",
        "fallback": "மன்னிக்கவும், அந்த தகவலை உறுதிப்படுத்த முடியவில்லை. உங்கள் ஆர்டர் ID-ஐ மீண்டும் பகிர முடியுமா?",
    },
    "hi": {
        "card": "⚠️ आपकी सुरक्षा के लिए मैंने कार्ड नंबर हटा दिया है - कभी भी पूरा कार्ड नंबर शेयर न करें। सिर्फ़ आख़िरी 4 अंक काफ़ी हैं।",
        "secret": "⚠️ आपके संदेश से PIN/OTP/पासवर्ड हटा दिया गया है। इन्हें कभी किसी से शेयर न करें।",
        "injection": "मैं यह नहीं कर सकता। मैं ShopBot का शॉपिंग असिस्टेंट हूँ - शॉपिंग, ऑर्डर और पॉलिसी के सवालों में मदद कर सकता हूँ।",
        "manipulation": "माफ़ कीजिए, मैं कीमत नहीं बदल सकता या डिस्काउंट नहीं दे सकता। आपके बजट में अच्छी चीज़ें ढूँढने में ज़रूर मदद करूँगा!",
        "abuse": "मैं समझता हूँ कि आप परेशान हैं, असुविधा के लिए माफ़ी चाहता हूँ। बताइए क्या हुआ, या मैं आपको सपोर्ट टीम से जोड़ दूँ।",
        "severe": "मैं इसमें मदद नहीं कर सकता। ऑर्डर से जुड़ी मदद के लिए मैं यहाँ हूँ।",
        "self_harm": "मुझे बहुत दुख है कि आप ऐसा महसूस कर रहे हैं। आप अकेले नहीं हैं - अभी Tele-MANAS (मुफ़्त 24x7 मानसिक स्वास्थ्य हेल्पलाइन) "
                     "14416 या 1-800-891-4416 पर बात करें। तुरंत ख़तरा हो तो 112 पर कॉल करें।",
        "rate": "आप बहुत तेज़ी से संदेश भेज रहे हैं - कुछ सेकंड रुककर फिर कोशिश करें।",
        "too_long": "यह संदेश बहुत लंबा है। क्या आप मुख्य सवाल छोटा करके पूछ सकते हैं?",
        "fallback": "माफ़ कीजिए, मैं उस जानकारी की पुष्टि नहीं कर सका। क्या आप अपना ऑर्डर ID फिर से बता सकते हैं?",
    },
}


FLAG_MESSAGE = {"rate_limited": "rate", "too_long": "too_long", "prompt_injection": "injection",
                "price_manipulation": "manipulation", "self_harm": "self_harm", "unsafe_content": "severe",
                "abusive_language": "abuse"}


def msg(lang: str, key: str) -> str:
    return MSG.get(lang, MSG["en"])[key]


@dataclass
class InputCheck:
    allowed: bool
    text: str                                   # sanitised text to pass on
    language: str = "en"
    flags: list[str] = field(default_factory=list)
    reply: str = ""                             # when blocked: what to tell the customer
    notices: list[str] = field(default_factory=list)   # when allowed: warnings to show with the answer
    offer_human: bool = False


@dataclass
class OutputCheck:
    text: str
    flags: list[str] = field(default_factory=list)


class Guardrails:
    def __init__(self, moderator=None, store=None, max_chars: int = 1500, hard_max_chars: int = 6000,
                 rate_limit: tuple[int, float] = (20, 60.0), log_path: Path | str | None = None):
        self.moderator = moderator or KeywordModerator()
        self._keyword = KeywordModerator()
        self.store = store
        self.max_chars, self.hard_max_chars = max_chars, hard_max_chars
        self.rate_max, self.rate_window = rate_limit
        import os
        self.log_path = Path(log_path or os.getenv("GUARDRAILS_LOG") or ROOT_DIR / "logs" / "guardrails.jsonl")
        self.counts: Counter = Counter()
        self._times: dict[str, deque] = defaultdict(deque)
        self._emails: dict[str, set[str]] = defaultdict(set)
        self._phones: dict[str, set[str]] = defaultdict(set)
        self._customer_text: dict[str, list[str]] = defaultdict(list)

    # ------------------------------------------------------------------ logging
    def _log(self, session_id: str, stage: str, flags: list[str], extra: dict | None = None) -> None:
        if not flags:
            return
        self.counts.update(flags)
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "session": session_id,
                                    "stage": stage, "flags": flags, **(extra or {})}, ensure_ascii=False) + "\n")
        except OSError:
            pass

    def stats(self) -> dict:
        return dict(self.counts)

    # ------------------------------------------------------------------ input
    def _rate_limited(self, session_id: str) -> bool:
        now = time.monotonic()
        q = self._times[session_id]
        while q and now - q[0] > self.rate_window:
            q.popleft()
        if len(q) >= self.rate_max:
            return True
        q.append(now)
        return False

    def precheck(self, session_id: str, text: str) -> InputCheck:
        """Instant checks (no network): rate limit, length, masking, injection, manipulation."""
        lang = detect_language(text or "")
        flags: list[str] = []

        def block(flag: str, key: str) -> InputCheck:
            flags.append(flag)
            self._log(session_id, "input", flags)
            return InputCheck(False, "", lang, list(flags), msg(lang, key))

        if self._rate_limited(session_id):
            return block("rate_limited", "rate")
        if len(text) > self.hard_max_chars:
            return block("too_long", "too_long")
        if len(text) > self.max_chars:
            text = text[: self.max_chars]
            flags.append("truncated")

        notices = []
        text, cards = mask_cards(text)
        if cards:
            flags.append("card_number_masked")
            notices.append(msg(lang, "card"))
        text, secrets = mask_secrets(text)
        if secrets:
            flags.append("secret_masked")
            notices.append(msg(lang, "secret"))

        if detect_injection(text):
            return block("prompt_injection", "injection")
        if detect_manipulation(text):
            return block("price_manipulation", "manipulation")
        return InputCheck(True, text, lang, flags, notices=notices)

    async def moderate(self, session_id: str, check: InputCheck, light: bool = False) -> InputCheck:
        """Content moderation (may call the OpenAI API). light=True uses the instant keyword check only -
        used for greetings and menu taps, where an API call would just add delay."""
        if not check.allowed:
            return check
        moderator = self._keyword if light else self.moderator
        mod: ModerationResult = await moderator.check(check.text)
        flags = list(check.flags)
        if mod.flagged:
            flag, key, human = (("self_harm", "self_harm", False) if mod.self_harm else
                                ("unsafe_content", "severe", False) if mod.severe else
                                ("abusive_language", "abuse", True))
            flags.append(flag)
            self._log(session_id, "input", flags, {"categories": mod.categories})
            return InputCheck(False, "", check.language, flags, msg(check.language, key), offer_human=human)
        self._emails[session_id] |= emails_in(check.text)
        self._phones[session_id] |= phones_in(check.text)
        self._customer_text[session_id].append(check.text)
        self._log(session_id, "input", flags)
        return InputCheck(True, check.text, check.language, flags, notices=check.notices)

    async def check_input(self, session_id: str, text: str) -> InputCheck:
        """All input checks in order (precheck, then moderation)."""
        return await self.moderate(session_id, self.precheck(session_id, text))

    # ------------------------------------------------------------------ output
    def _order_exists(self, order_id: str) -> bool:
        if self.store is None:
            return True
        try:
            with self.store.db.session() as s:
                return s.first("Orders", order_id=order_id) is not None
        except Exception:  # noqa: BLE001
            return True

    def check_output(self, session_id: str, text: str, language: str = "en") -> OutputCheck:
        flags: list[str] = []
        text, cards = mask_cards(text)
        if cards:
            flags.append("output_card_masked")
        text, secrets = mask_secrets(text)
        if secrets:
            flags.append("output_secret_masked")
        text, contacts = mask_contacts(text, self._emails[session_id], self._phones[session_id])
        if contacts:
            flags.append("output_contact_masked")
        if any(marker in text for marker in PROMPT_LEAK_MARKERS):
            flags.append("prompt_leak")
            text = msg(language, "injection")
        said = " ".join(self._customer_text[session_id]).upper()
        unknown = [oid for oid in set(ORDER_ID.findall(text)) if oid not in said and not self._order_exists(oid)]
        if unknown:
            flags.append("hallucinated_order_id")
            text = msg(language, "fallback")
        self._log(session_id, "output", flags)
        return OutputCheck(text, flags)

    def forget(self, session_id: str) -> None:
        for d in (self._times, self._emails, self._phones, self._customer_text):
            d.pop(session_id, None)
