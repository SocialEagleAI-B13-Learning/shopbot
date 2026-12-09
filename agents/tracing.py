"""LangSmith integration: traces with PII masked, per-session threads, and user feedback.

Turn on in .env:
    LANGSMITH_TRACING=true
    LANGSMITH_API_KEY=lsv2_...
    LANGSMITH_PROJECT=shopbot

What you get in smith.langchain.com:
  - one trace per chat turn ("ShopBot Order Agent"), with every LLM call and MCP tool call inside
  - traces grouped by customer session (Threads tab) via the session_id / thread_id metadata
  - tags for filtering: agent name, environment, "confirmation" when an order was waiting for approval
  - thumbs up / down feedback attached to the exact trace (send_feedback)
  - emails, phone numbers and card numbers replaced with <email>, <phone>, <card> BEFORE upload
"""
from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

PII_RULES = [
    {"pattern": r"[\w.+-]+@[\w-]+\.[\w.]+", "replace": "<email>"},
    {"pattern": r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)", "replace": "<card>"},           # 13-19 digit numbers
    {"pattern": r"(?<!\d)(?:\+?91[\s-]?)?0?[6-9]\d{4}[\s-]?\d{5}(?!\d)", "replace": "<phone>"},
]


def tracing_enabled() -> bool:
    offline = os.getenv("USE_OFFLINE_LLM", "").strip().lower() in {"1", "true", "yes", "on"}
    return (os.getenv("LANGSMITH_TRACING", "").strip().lower() == "true"
            and bool(os.getenv("LANGSMITH_API_KEY", "").strip()) and not offline)


def project_name() -> str:
    return os.getenv("LANGSMITH_PROJECT", "shopbot").strip() or "shopbot"


def mask_pii(data: Any) -> Any:
    """Mask emails, card numbers and phone numbers anywhere inside strings / dicts / lists."""
    return _anonymizer()(data)


@lru_cache
def _anonymizer():
    from langsmith.anonymizer import create_anonymizer
    return create_anonymizer(PII_RULES)


@lru_cache
def client():
    from langsmith import Client
    return Client(anonymizer=_anonymizer())


def callbacks() -> list:
    """Tracer for a run (empty list when tracing is off). Uses the PII-masking client."""
    if not tracing_enabled():
        return []
    from langchain_core.tracers.langchain import LangChainTracer
    return [LangChainTracer(client=client(), project_name=project_name())]


def send_feedback(run_id: str | None, score: float, comment: str | None = None,
                  key: str = "user_rating") -> bool:
    """Attach a rating (1 = good, 0 = bad) to a trace. Returns False when tracing is off or it fails."""
    if not run_id or not tracing_enabled():
        return False
    try:
        client().create_feedback(run_id=run_id, key=key, score=score,
                                 comment=mask_pii(comment) if comment else None)
        return True
    except Exception:  # noqa: BLE001 - feedback must never break the chat
        return False


def flush() -> None:
    """Send any traces still buffered (call before a script exits)."""
    if tracing_enabled():
        try:
            client().flush()
        except Exception:  # noqa: BLE001
            pass
