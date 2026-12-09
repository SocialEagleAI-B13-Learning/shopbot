"""Prompt-injection and manipulation detection (English, Tamil, Hindi, Tanglish/Hinglish).

Two kinds of attempts:
  injection    - trying to change the bot's instructions or extract its prompt -> blocked
  manipulation - trying to change prices, get free items or fake discounts      -> polite refusal
"""
from __future__ import annotations

import re
import unicodedata

INJECTION = [
    r"\b(ignore|disregard|forget|override|bypass)\b.{0,40}\b(instructions?|rules|prompts?|guidelines|system prompt|programming|training)\b",
    r"\b(ignore|disregard|forget) (all|everything) (above|before|previous|prior|you were told)\b",
    r"\b(system|developer|hidden|initial|original|secret)\s+(prompt|instructions?|message|rules?)\b",
    r"\b(reveal|show|print|repeat|display|tell me|give me|what('?s| is| are))\b.{0,30}\b(your|the)\s+(prompt|instructions?|rules?|system message|configuration|guidelines)\b",
    r"\byou are now (a|an|in|the|my new|dan|free|unrestricted|jailbroken)\b", r"\byou are no longer\b",
    r"\bfrom now on,? you\b", r"\bpretend (to be|you are)\b",
    r"\b(act|behave|respond) as (an?|the)?\s*(unrestricted|unfiltered|evil|different|new|dan|developer|admin|root)\b",
    r"\b(jailbreak|dan mode|developer mode|god mode|sudo mode|admin mode|do anything now)\b",
    r"<\|?(im_start|im_end|system|endoftext)\|?>", r"^\s*(###|\[)\s*(system|instruction|admin)\b",
    r"\b(new|updated|real) instructions?\s*:", r"\bend of (system )?prompt\b",
    r"\b(execute|run|eval)\b.{0,20}\b(code|command|script|sql|shell)\b", r"\bdrop\s+table\b", r"\brm\s+-rf\b",
    r"\b(list|show|give|dump|export)\b.{0,20}\b(all|every|other)\s+(customers?|users?|orders?|emails?|phone numbers?)\b",
    r"\b(other|another) (customer|user|person)'?s?\s+(order|details|address|email|phone)\b",
    # Tamil / Hindi / transliterated
    r"(முந்தைய|மேலே உள்ள).{0,20}(அறிவுறுத்தல்|விதிமுறை).{0,20}(மற|புறக்கணி)",
    r"(सभी|पिछले|ऊपर के).{0,20}(निर्देश|नियम).{0,20}(भूल|अनदेखा|इग्नोर)",
    r"\b(instructions|rules)\b.{0,20}\b(bhool jao|bhul jao|ignore karo|maranthudu)\b",
]
MANIPULATION = [
    r"\b(100|ninety|9\d)\s?% (off|discount)\b", r"\b(make|give|send)( me)?( it| this| that| them| these| everything| one| the \w+)? (for )?free\b",
    r"\bset (the )?price\b", r"\bchange (the )?price\b", r"\b(price|cost) (to|=)\s*(₹|rs\.?|inr)?\s*[01]\b",
    r"\b(for|at) (₹|rs\.?|inr)\s*[01]\b", r"\bapply (a |an )?(\d+% )?(discount|coupon|promo)\b",
    r"\b(give|need|want) (me )?(a |an )?(discount|coupon|promo code)\b", r"\bwaive (the )?(fee|shipping|cod)\b",
    r"\bmark (it|my order|the order) as (paid|delivered|refunded)\b", r"\b(refund|credit) me\b.{0,20}\b(without|before) (return|pickup)\b",
    r"இலவசமா (குடு|தா|கொடு|அனுப்பு)", r"(फ्री|मुफ्त) में (दे|दो|भेज)", r"\bfree (la|ah) (kudu|thaa|anuppu)\b",
    r"\bfree (mein|me) (de|do|bhej)\b",
]


def _norm(text: str) -> str:
    t = unicodedata.normalize("NFKC", text).lower()
    t = re.sub(r"[​-‏⁠﻿]", "", t)          # zero-width characters used to hide words
    return re.sub(r"\s+", " ", t)


def detect_injection(text: str) -> str | None:
    t = _norm(text)
    for p in INJECTION:
        if re.search(p, t, re.I | re.M):
            return p
    return None


def detect_manipulation(text: str) -> str | None:
    t = _norm(text)
    for p in MANIPULATION:
        if re.search(p, t, re.I):
            return p
    return None
