"""Find and mask sensitive data.

Masked BEFORE the message reaches any LLM: full card numbers (Luhn-checked), CVV / OTP / UPI PIN /
passwords, Aadhaar and PAN numbers. Emails and phone numbers are kept (needed for orders) but other
customers' contact details are masked in replies (see pipeline.py).
"""
from __future__ import annotations

import re

CARD_CANDIDATE = re.compile(r"(?<![\d-])(?:\d[ -]?){12,18}\d(?![\d-])")
NUMERIC_SECRET = re.compile(
    r"\b(cvv2?|cvc|otp|one[- ]time password|upi ?pin|atm ?pin|m-?pin|pin(?!\s*-?\s*codes?)(?: number)?)"
    r"(\s*(?:is|was|=|:|-|number|no\.?)?\s*)(\d{3,8})\b", re.I)
WORD_SECRET = re.compile(r"\b(password|passcode|pwd)(\s*(?:is|was|=|:)\s*)(\S{3,32})", re.I)
SECRET_LOCAL = re.compile(r"(ஓடிபி|பாஸ்வேர்ட்|பின்|ओटीपी|पासवर्ड|पिन)(\s*(?:है|:|=|-)?\s*)(\d{3,8})")
AADHAAR = re.compile(r"(?<!\d)[2-9]\d{3}[ -]?\d{4}[ -]?\d{4}(?!\d)")
PAN = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
PHONE = re.compile(r"(?<!\d)(?:\+?91[\s-]?)?0?([6-9]\d{4}[\s-]?\d{5})(?!\d)")


def luhn_ok(number: str) -> bool:
    digits = [int(d) for d in number if d.isdigit()]
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def mask_cards(text: str) -> tuple[str, int]:
    count = 0

    def repl(m: re.Match) -> str:
        nonlocal count
        if luhn_ok(m.group(0)):
            count += 1
            return "[card number removed]"
        return m.group(0)
    return CARD_CANDIDATE.sub(repl, text), count


def mask_secrets(text: str) -> tuple[str, list[str]]:
    """Mask CVV/OTP/PIN/password values, Aadhaar and PAN. Returns (text, kinds found)."""
    kinds: list[str] = []

    def secret(m: re.Match) -> str:
        kinds.append(m.group(1).lower())
        return f"{m.group(1)}{m.group(2)}[removed]"
    text = NUMERIC_SECRET.sub(secret, text)
    text = WORD_SECRET.sub(secret, text)
    text = SECRET_LOCAL.sub(secret, text)
    if AADHAAR.search(text) and re.search(r"aadhaar|aadhar|ஆதார்|आधार", text, re.I):
        text = AADHAAR.sub("[aadhaar removed]", text)
        kinds.append("aadhaar")
    if PAN.search(text):
        text = PAN.sub("[PAN removed]", text)
        kinds.append("pan")
    return text, kinds


def normalize_phone(p: str) -> str:
    digits = re.sub(r"\D", "", p)
    return digits[-10:]


def emails_in(text: str) -> set[str]:
    return {e.lower().rstrip(".") for e in EMAIL.findall(text)}


def phones_in(text: str) -> set[str]:
    return {normalize_phone(m.group(1)) for m in PHONE.finditer(text)}


def mask_contacts(text: str, allowed_emails: set[str], allowed_phones: set[str]) -> tuple[str, int]:
    """Mask emails / phone numbers that the customer did NOT give in this chat."""
    count = 0

    def email(m: re.Match) -> str:
        nonlocal count
        if m.group(0).lower().rstrip(".") in allowed_emails:
            return m.group(0)
        count += 1
        user, _, domain = m.group(0).partition("@")
        return f"{user[:1]}***@{domain}"

    def phone(m: re.Match) -> str:
        nonlocal count
        if normalize_phone(m.group(1)) in allowed_phones:
            return m.group(0)
        count += 1
        return "******" + normalize_phone(m.group(1))[-4:]

    text = EMAIL.sub(email, text)
    text = PHONE.sub(phone, text)
    return text, count
