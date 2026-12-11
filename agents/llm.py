"""Chat model factory. Every agent gets its LLM from here, so switching models is one .env change.

    OpenAI (default)          GPT-5.6 Terra (agents) / Luna (router)
    USE_OFFLINE_LLM=true      Hermes 3 on Ollama - no internet needed
    LLM_FALLBACK_TO_OLLAMA    OpenAI first; if a call fails, the same call is retried on Hermes

Agents call with_tools() / with_schema() instead of llm.bind_tools() / llm.with_structured_output(),
so the fallback also covers tool calling and structured routing.
"""
from __future__ import annotations

import logging
import os
from typing import Any, Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable

from app.config import Settings

log = logging.getLogger("shopbot.llm")
Role = Literal["router", "agent"]

# primary model id -> Hermes fallback (pydantic models can't carry extra attributes)
_FALLBACKS: dict[int, BaseChatModel] = {}
_KEEP: list[BaseChatModel] = []                 # keep primaries alive so ids are never reused


def ollama_llm(cfg: Settings | None = None) -> BaseChatModel:
    from langchain_ollama import ChatOllama
    cfg = cfg or Settings()
    return ChatOllama(model=cfg.ollama_model, base_url=cfg.ollama_base_url, temperature=0.2,
                      num_ctx=cfg.ollama_num_ctx, keep_alive="30m")


def openai_llm(role: Role, cfg: Settings | None = None) -> BaseChatModel:
    from langchain_openai import ChatOpenAI
    cfg = cfg or Settings()
    if not cfg.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY is not set in .env (or set USE_OFFLINE_LLM=true to use Hermes)")
    model = cfg.model_router if role == "router" else cfg.model_agent
    # Less hidden "thinking" = faster replies. low suits shopping chat; raise it in .env if answers get worse.
    effort = os.getenv("OPENAI_REASONING_EFFORT", "low").strip().lower()
    extra = {"reasoning": {"effort": effort}} if effort not in {"", "none", "off", "default"} else {}
    fast_fail = cfg.llm_fallback_to_ollama          # with a fallback, don't make the customer wait for retries
    return ChatOpenAI(model=model, api_key=cfg.openai_api_key, use_responses_api=True,
                      timeout=20 if fast_fail else 60, max_retries=0 if fast_fail else 2, **extra)


def get_llm(role: Role = "agent", cfg: Settings | None = None) -> BaseChatModel:
    """router -> fast/cheap model (Manager agent); agent -> stronger tool-calling model."""
    cfg = cfg or Settings()
    if cfg.use_offline_llm:
        return ollama_llm(cfg)
    llm = openai_llm(role, cfg)
    if cfg.llm_fallback_to_ollama:
        _FALLBACKS[id(llm)] = ollama_llm(cfg)
        _KEEP.append(llm)
    return llm


def fallback_of(llm: Any) -> BaseChatModel | None:
    return _FALLBACKS.get(id(llm))


def with_tools(llm: BaseChatModel, tools: list) -> Runnable:
    bound = llm.bind_tools(tools)
    fb = fallback_of(llm)
    return bound.with_fallbacks([fb.bind_tools(tools)]) if fb is not None else bound


def with_schema(llm: BaseChatModel, schema: Any) -> Runnable:
    structured = llm.with_structured_output(schema)
    fb = fallback_of(llm)
    return structured.with_fallbacks([fb.with_structured_output(schema)]) if fb is not None else structured


def describe(cfg: Settings | None = None) -> dict:
    """What the /health endpoint and the UI show."""
    cfg = cfg or Settings()
    framework = "langgraph" if cfg.agent_framework == "langgraph" else "crewai"
    if cfg.use_offline_llm:
        return {"provider": "ollama", "router": "rules", "agent": f"{cfg.ollama_model} (offline)", "fallback": None,
                "framework": framework}
    return {"provider": "openai", "router": cfg.model_router, "agent": cfg.model_agent,
            "fallback": cfg.ollama_model if cfg.llm_fallback_to_ollama else None, "framework": framework}
