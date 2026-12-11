"""The model behind every ShopBot CrewAI agent.

ShopBotCrewLLM is a CrewAI BaseLLM that wraps one or more models and adds what ShopBot needs:
  - fallback: if the first model fails (no internet, quota), the next one answers (GPT-5.6 -> Hermes 3)
  - LangSmith: every model call is a child run of the turn's trace, with PII masked
  - live progress: "💭 Thinking" events for the streaming endpoint

Each wrapped model is either
  - a CrewAI LLM (default, CREWAI_LLM=native): crewai.LLM("gpt-5.6-terra") or crewai.LLM("ollama/hermes3"), or
  - a LangChain chat model (CREWAI_LLM=langchain): our agents.llm.get_llm() models, which also lets tests use
    the same scripted fake models as the LangGraph agents.
"""
from __future__ import annotations

import json
import logging
import os
from typing import Any

from crewai.llms.base_llm import BaseLLM
from pydantic import ConfigDict, Field

from agents.crew.run_context import RunContext
from app.config import Settings

log = logging.getLogger("shopbot.crew")


# ----------------------------------------------------------------------------- LangChain <-> CrewAI messages
def to_langchain(messages: str | list[dict]) -> list:
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
    if isinstance(messages, str):
        return [HumanMessage(messages)]
    out = []
    for m in messages:
        role, content = m.get("role"), m.get("content") or ""
        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False, default=str)
        if role == "system":
            out.append(SystemMessage(content))
        elif role == "assistant":
            calls = []
            for i, tc in enumerate(m.get("tool_calls") or []):
                fn = tc.get("function", tc) if isinstance(tc, dict) else {}
                args = fn.get("arguments", {})
                if isinstance(args, str):
                    try:
                        args = json.loads(args or "{}")
                    except json.JSONDecodeError:
                        args = {}
                calls.append({"name": fn.get("name", ""), "args": args, "id": tc.get("id") or f"call_{i}"})
            out.append(AIMessage(content=content if content != "None" else "", tool_calls=calls))
        elif role == "tool":
            out.append(ToolMessage(content=content, tool_call_id=m.get("tool_call_id") or "call_0",
                                   name=m.get("name") or ""))
        else:
            out.append(HumanMessage(content))
    return out


def to_openai_tool_calls(ai: Any) -> list[dict]:
    return [{"id": tc.get("id") or f"call_{i}", "type": "function",
             "function": {"name": tc["name"], "arguments": json.dumps(tc.get("args") or {}, ensure_ascii=False)}}
            for i, tc in enumerate(ai.tool_calls)]


def _is_langchain(model: Any) -> bool:
    try:
        from langchain_core.language_models import BaseLanguageModel
        return isinstance(model, BaseLanguageModel) or hasattr(model, "bind_tools") and hasattr(model, "ainvoke")
    except ImportError:  # pragma: no cover
        return False


# ----------------------------------------------------------------------------- the wrapper
class ShopBotCrewLLM(BaseLLM):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    models: list[Any] = Field(default_factory=list)      # primary first, then fallbacks
    ctx: RunContext | None = None                        # set per turn

    def for_run(self, ctx: RunContext) -> "ShopBotCrewLLM":
        return ShopBotCrewLLM(model=self.model, models=self.models, ctx=ctx)

    def supports_function_calling(self) -> bool:
        return True

    def supports_stop_words(self) -> bool:
        return False

    def get_context_window_size(self) -> int:
        return 128_000

    def get_input_tokens_count(self, messages: Any, tools: list | None = None, response_model: Any = None) -> int:
        """CrewAI's context-window check. Native CrewAI models can count; otherwise ~4 characters per token."""
        first = self.models[0] if self.models else None
        if first is not None and not _is_langchain(first):
            try:
                return first.get_input_tokens_count(messages, tools=tools, response_model=response_model)
            except Exception:  # noqa: BLE001
                pass
        if isinstance(messages, str):
            chars = len(messages)
        else:
            chars = sum(len(str(m.get("content") or "")) for m in messages)
        return chars // 4 + len(json.dumps(tools or [], default=str)) // 4 + 1

    # CrewAI calls this from a worker thread (also for akickoff)
    def call(self, messages: Any, tools: list | None = None, callbacks: list | None = None,
             available_functions: dict | None = None, from_task: Any = None, from_agent: Any = None,
             response_model: Any = None) -> Any:
        ctx = self.ctx
        if ctx:
            ctx.emit({"type": "thinking", "agent": ctx.agent, "label": "💭 Thinking"})
        run = ctx.child(self.model, "llm", {"messages": messages if isinstance(messages, list) else
                                              [{"role": "user", "content": messages}]}) if ctx else None
        last: Exception | None = None
        for i, model in enumerate(self.models):
            try:
                result = self._call_one(model, messages, tools, callbacks, available_functions, from_task,
                                        from_agent, response_model)
                RunContext.end(run, {"output": result if isinstance(result, (str, list)) else str(result),
                                     "model_index": i})
                return result
            except (NotImplementedError, TypeError, AttributeError, KeyError):
                RunContext.end(run, error="programming error")
                raise                                       # bugs must fail loudly, not look like an outage
            except Exception as exc:  # noqa: BLE001 - try the next model
                last = exc
                if i + 1 < len(self.models):
                    log.warning("model %s failed (%s: %s) - switching to the backup model",
                                i, type(exc).__name__, exc)
        RunContext.end(run, error=f"{type(last).__name__}: {last}")
        raise last if last else RuntimeError("no model configured")

    async def acall(self, *args: Any, **kwargs: Any) -> Any:  # pragma: no cover - CrewAI uses call()
        import asyncio
        return await asyncio.to_thread(self.call, *args, **kwargs)

    def _call_one(self, model: Any, messages: Any, tools: list | None, callbacks: list | None,
                  available_functions: dict | None, from_task: Any, from_agent: Any, response_model: Any) -> Any:
        if not _is_langchain(model):                         # a CrewAI LLM
            return model.call(messages, tools=tools, callbacks=callbacks, available_functions=available_functions,
                              from_task=from_task, from_agent=from_agent, response_model=response_model)
        return self._run(self._langchain_call(model, messages, tools, response_model))

    def _run(self, coro: Any) -> Any:
        if self.ctx is not None:
            return self.ctx.run(coro)
        import asyncio
        return asyncio.run(coro)

    @staticmethod
    async def _langchain_call(model: Any, messages: Any, tools: list | None, response_model: Any) -> Any:
        from agents.llm import with_schema, with_tools
        lc_messages = to_langchain(messages)
        if response_model is not None and not tools:
            return await with_schema(model, response_model).ainvoke(lc_messages)
        runnable = with_tools(model, tools) if tools else model
        ai = await runnable.ainvoke(lc_messages)
        if getattr(ai, "tool_calls", None):
            return to_openai_tool_calls(ai)
        return ai.text


# ----------------------------------------------------------------------------- factory
def _native_openai(role: str, cfg: Settings) -> Any:
    from crewai import LLM
    if not cfg.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY is not set in .env (or set USE_OFFLINE_LLM=true to use Hermes)")
    effort = os.getenv("OPENAI_REASONING_EFFORT", "low").strip().lower()
    extra = {"reasoning_effort": effort} if effort not in {"", "none", "off", "default"} else {}
    fast_fail = cfg.llm_fallback_to_ollama
    return LLM(model=cfg.model_router if role == "router" else cfg.model_agent, api_key=cfg.openai_api_key,
               timeout=20 if fast_fail else 60, max_retries=0 if fast_fail else 2, **extra)


def _native_ollama(cfg: Settings) -> Any:
    from crewai import LLM
    return LLM(model=f"ollama/{cfg.ollama_model}", base_url=cfg.ollama_base_url.rstrip("/") + "/v1",
               api_key="ollama", temperature=0.2)


def crew_llm(role: str = "agent", cfg: Settings | None = None, model: Any = None) -> ShopBotCrewLLM:
    """The model for a CrewAI agent. `model` (a LangChain or CrewAI model) overrides the .env choice."""
    cfg = cfg or Settings()
    if model is not None:
        if isinstance(model, ShopBotCrewLLM):
            return model
        name = getattr(model, "model", None) or getattr(model, "model_name", None) or type(model).__name__
        return ShopBotCrewLLM(model=str(name), models=[model])
    if cfg.crewai_llm == "langchain":
        from agents.llm import get_llm
        lc = get_llm("router" if role == "router" else "agent", cfg)
        return ShopBotCrewLLM(model=str(getattr(lc, "model_name", None) or getattr(lc, "model", "llm")),
                              models=[lc])                  # LangChain fallback is built into get_llm()
    if cfg.use_offline_llm:
        return ShopBotCrewLLM(model=f"ollama/{cfg.ollama_model}", models=[_native_ollama(cfg)])
    primary = _native_openai(role, cfg)
    models = [primary] + ([_native_ollama(cfg)] if cfg.llm_fallback_to_ollama else [])
    return ShopBotCrewLLM(model=primary.model, models=models)
