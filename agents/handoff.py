"""Live human handoff: when a customer is escalated, a support person can chat with them directly.

Life of a handoff:
    waiting   - escalation ticket created, team alerted (email + Slack); customer messages are queued
    connected - a support person joined from the Support Console; both sides chat live
    closed    - the support person ended the chat, or the customer went "back to ShopBot"
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

IST = timezone(timedelta(hours=5, minutes=30))          # fixed offset: works on Windows without tzdata
TICKET_RE = re.compile(r"\bTKT\d{4,}\b")
BACK_TO_BOT = {"back to bot", "back to shopbot", "bot", "shopbot", "talk to bot", "cancel chat", "end chat",
               "↩️ back to shopbot", "பாட்", "ஷாப்பாட்", "பாட் கிட்ட", "बॉट", "शॉपबॉट", "वापस बॉट"}

TEXT = {
    "en": {
        "started": "🙋 Connecting you to a support agent (ticket {ticket}) - please stay in this chat. "
                   "You can keep typing; they'll see your messages.",
        "started_after_hours": "🙋 I've passed your request to our support team (ticket {ticket}). Our team is "
                               "available {hours}, so they'll reply by email within {email_hours} hours. You can "
                               "keep typing here; they'll see your messages.",
        "queued": "✅ Your message has been passed to our support team. An agent will join shortly (ticket {ticket}).",
        "joined": "👋 {agent} from our support team has joined the chat.",
        "closed": "✅ {agent} has ended the chat. You're back with ShopBot - how else can I help?",
        "back": "↩️ You're back with ShopBot. Your ticket {ticket} stays open and our team will still follow up.",
        "opt_back": "↩️ Back to ShopBot",
    },
    "ta": {
        "started": "🙋 உங்கள் கோரிக்கையை எங்கள் சப்போர்ட் குழுவுக்கு அனுப்பினேன் (டிக்கெட் {ticket}). ஒரு சப்போர்ட் "
                   "ஏஜென்ட் விரைவில் இந்த சாட்டில் இணைவார் - இங்கேயே இருங்கள். நீங்கள் தொடர்ந்து டைப் செய்யலாம்.",
        "started_after_hours": "🙋 உங்கள் கோரிக்கையை சப்போர்ட் குழுவுக்கு அனுப்பினேன் (டிக்கெட் {ticket}). எங்கள் குழு "
                               "{hours} கிடைக்கும் - {email_hours} மணி நேரத்திற்குள் மின்னஞ்சலில் பதில் வரும்.",
        "queued": "✅ உங்கள் செய்தி சப்போர்ட் குழுவுக்கு அனுப்பப்பட்டது. ஒரு ஏஜென்ட் விரைவில் இணைவார் (டிக்கெட் {ticket}).",
        "joined": "👋 எங்கள் சப்போர்ட் குழுவிலிருந்து {agent} சாட்டில் இணைந்துள்ளார்.",
        "closed": "✅ {agent} சாட்டை முடித்தார். நீங்கள் மீண்டும் ShopBot-உடன் இருக்கிறீர்கள் - வேறு என்ன உதவி வேண்டும்?",
        "back": "↩️ நீங்கள் மீண்டும் ShopBot-உடன் இருக்கிறீர்கள். டிக்கெட் {ticket} திறந்தே இருக்கும்.",
        "opt_back": "↩️ ShopBot-க்கு திரும்பு",
    },
    "hi": {
        "started": "🙋 मैंने आपका अनुरोध हमारी सपोर्ट टीम को भेज दिया है (टिकट {ticket})। एक सपोर्ट एजेंट जल्द ही इस "
                   "चैट में जुड़ेंगे - कृपया यहीं रहें। आप लिखते रहें, वे आपके संदेश देखेंगे।",
        "started_after_hours": "🙋 मैंने आपका अनुरोध सपोर्ट टीम को भेज दिया है (टिकट {ticket})। हमारी टीम {hours} "
                               "उपलब्ध है, इसलिए {email_hours} घंटे में ईमेल से जवाब मिलेगा।",
        "queued": "✅ आपका संदेश सपोर्ट टीम को भेज दिया गया है। एक एजेंट जल्द जुड़ेंगे (टिकट {ticket})।",
        "joined": "👋 हमारी सपोर्ट टीम से {agent} चैट में जुड़ गए हैं।",
        "closed": "✅ {agent} ने चैट समाप्त की। आप फिर से ShopBot के साथ हैं - और क्या मदद करूँ?",
        "back": "↩️ आप फिर से ShopBot के साथ हैं। आपका टिकट {ticket} खुला रहेगा।",
        "opt_back": "↩️ ShopBot पर वापस",
    },
}


def ht(lang: str, key: str, **kw) -> str:
    return TEXT.get(lang, TEXT["en"])[key].format(**kw)


def within_support_hours(now: datetime | None = None, start: int = 9, end: int = 21) -> bool:
    now = (now or datetime.now(IST)).astimezone(IST)
    return start <= now.hour < end


def wants_bot(text: str) -> bool:
    return text.strip().lower().rstrip(".!") in BACK_TO_BOT


@dataclass
class Handoff:
    ticket_id: str
    language: str = "en"
    status: str = "waiting"                   # waiting / connected / closed
    agent_name: str = ""
    started: float = field(default_factory=time.time)
    joined: float | None = None
    messages: list[dict] = field(default_factory=list)   # {speaker: customer|agent|system, text, ts}
    notified: dict = field(default_factory=dict)          # alert delivery results
    ticket: dict = field(default_factory=dict)            # customer name, email, order, priority, message

    @property
    def active(self) -> bool:
        return self.status in {"waiting", "connected"}

    def add(self, speaker: str, text: str) -> dict:
        m = {"speaker": speaker, "text": text, "ts": time.strftime("%H:%M"), "n": len(self.messages)}
        self.messages.append(m)
        return m

    def public(self, since: int = 0) -> dict:
        return {"ticket_id": self.ticket_id, "status": self.status, "agent_name": self.agent_name,
                "customer_name": self.ticket.get("customer_name", ""), "order_id": self.ticket.get("order_id", ""),
                "priority": self.ticket.get("priority", ""), "issue": self.ticket.get("message", ""),
                "waiting_s": int((self.joined or time.time()) - self.started), "language": self.language,
                "messages": self.messages[since:], "next": len(self.messages), "notified": self.notified}
