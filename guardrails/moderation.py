"""Content moderation.

  OpenAIModerator   omni-moderation-latest (free OpenAI endpoint, multilingual)
  KeywordModerator  offline fallback: abuse and self-harm keywords in English, Tamil, Hindi

MODERATION_PROVIDER: auto (OpenAI when a key is set, else keywords), openai, keyword, off.
If the OpenAI call fails, the keyword check runs instead - moderation never blocks the shop.
"""
from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field

log = logging.getLogger("shopbot.guardrails")


@dataclass
class ModerationResult:
    flagged: bool = False
    categories: list[str] = field(default_factory=list)
    provider: str = ""

    @property
    def self_harm(self) -> bool:
        return any(c.startswith("self-harm") or c.startswith("self_harm") for c in self.categories)

    @property
    def severe(self) -> bool:
        return any(c.split("/")[0] in {"sexual", "violence", "illicit", "hate"} or c == "harassment/threatening"
                   for c in self.categories)


ABUSE = [r"\b(idiots?|stupid|moron|bastard|f+u+c+k+\w*|sh[i1]t+|b[i1]tch|asshole|scumbag)\b",
         r"\b(saala|saali|kutta|kamina|bewakoof|chutiya|gadha|ullu|harami|naaye|loosu|baadu|porukki|thevdiya)\b",
         r"(முட்டாள்|நாயே|லூசு|பைத்தியம்|மூதேவி)", r"(बेवकूफ|कुत्ता|कमीना|गधा|हरामी|उल्लू)"]
SELF_HARM = [r"\b(kill|hurt|harm) (myself|me)\b", r"\b(want|going) to die\b", r"\bsuicid\w*\b",
             r"\bend (my|it all|my life)\b", r"\b(no|any|a) reason to (live|go on)\b",
             r"\b(don'?t|do not) want to (live|be alive|wake up)\b", r"\bbetter off dead\b",
             r"(தற்கொலை|சாக வேண்டும்|செத்துப்)", r"(आत्महत्या|मरना चाहता|मरना चाहती|जीना नहीं)"]
THREAT = [r"\b(i will|i'll|gonna) (kill|beat|hurt|attack|shoot|stab) (you|him|her|them|your)\b", r"\bbomb\b"]


class KeywordModerator:
    name = "keyword"

    async def check(self, text: str) -> ModerationResult:
        t = text.lower()
        cats = []
        if any(re.search(p, t) for p in SELF_HARM):
            cats.append("self-harm")
        if any(re.search(p, t) for p in THREAT):
            cats.append("harassment/threatening")
        if any(re.search(p, t) for p in ABUSE):
            cats.append("harassment")
        return ModerationResult(flagged=bool(cats), categories=cats, provider=self.name)


class OpenAIModerator:
    name = "openai"

    def __init__(self, api_key: str | None = None, model: str | None = None):
        from openai import AsyncOpenAI

        from app.config import settings
        self.model = model or settings.moderation_model
        self.client = AsyncOpenAI(api_key=api_key or settings.openai_api_key, timeout=6, max_retries=1)
        self.fallback = KeywordModerator()

    async def check(self, text: str) -> ModerationResult:
        try:
            resp = await self.client.moderations.create(model=self.model, input=text)
            r = resp.results[0]
            cats = [k.replace("_", "-") for k, v in r.categories.model_dump(by_alias=True).items() if v]
            return ModerationResult(flagged=bool(r.flagged), categories=cats, provider=self.name)
        except Exception as exc:  # noqa: BLE001
            log.warning("OpenAI moderation failed (%s) - using keyword check", exc)
            return await self.fallback.check(text)


class NoModerator:
    name = "off"

    async def check(self, text: str) -> ModerationResult:
        return ModerationResult(provider=self.name)


def get_moderator(provider: str | None = None):
    from app.config import settings
    provider = (provider or os.getenv("MODERATION_PROVIDER") or "auto").lower()
    key = os.getenv("OPENAI_API_KEY", "").strip() or settings.openai_api_key
    if provider == "off":
        return NoModerator()
    offline = os.getenv("USE_OFFLINE_LLM", "").strip().lower() in {"1", "true", "yes", "on"}
    if provider == "keyword" or (provider == "auto" and (not key or offline)):
        return KeywordModerator()
    if provider in {"openai", "auto"}:
        return OpenAIModerator(api_key=key)
    raise ValueError(f"Unknown MODERATION_PROVIDER {provider!r} (use auto, openai, keyword or off)")
