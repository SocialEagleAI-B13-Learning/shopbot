"""One place for "today", so demos and tests can freeze the date.

Set SHOPBOT_TODAY=2026-12-15 in .env to pretend it is that day (handy for demos).
"""
from __future__ import annotations

import os
from datetime import date, datetime


def today() -> date:
    fixed = os.getenv("SHOPBOT_TODAY", "").strip()
    if fixed:
        return date.fromisoformat(fixed)
    return date.today()


def now_iso() -> str:
    """Timestamp string like 2026-12-09 08:45 (uses the frozen date if one is set)."""
    t = datetime.now()
    d = today()
    return f"{d.isoformat()} {t:%H:%M}"
