"""Per-turn state shared by the CrewAI LLM wrapper and the MCP tools.

CrewAI runs model calls and tools in a worker thread, so anything they need from the app (the event loop that
owns the MCP connection, the session ID, the live-progress sink, the LangSmith trace) is passed in here
instead of through context variables.
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from agents import tracing

log = logging.getLogger("shopbot.crew")


@dataclass
class RunContext:
    session_id: str
    agent: str                                   # "order" / "support" / "manager" (progress labels)
    loop: asyncio.AbstractEventLoop
    sink: Callable[[dict], None] | None = None
    tools_used: list[str] = field(default_factory=list)
    events: list[dict] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)
    pending: dict | None = None                  # {"calls": [...], "payload": {...}} when Confirm is needed
    trace: Any = None                            # LangSmith RunTree for this turn (None when tracing is off)
    confirm_builder: Callable[..., Awaitable[dict]] | None = None
    toolbox: Any = None

    # -- progress events for the streaming endpoint
    def emit(self, event: dict) -> None:
        if not self.sink:
            return
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is self.loop or not self.loop.is_running():
            self._deliver(event)
        else:                                    # CrewAI worker thread: hand it to the app's loop (asyncio.Queue)
            self.loop.call_soon_threadsafe(self._deliver, event)

    def _deliver(self, event: dict) -> None:
        try:
            self.sink(event)
        except Exception:  # noqa: BLE001 - progress must never break the chat
            pass

    # -- run a coroutine on the app's event loop from CrewAI's worker thread
    def run(self, coro: Awaitable[Any], timeout: float = 120) -> Any:
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is not None and running is self.loop:
            coro.close()                         # would deadlock: CrewAI always calls us from a worker thread
            raise RuntimeError("RunContext.run() called on the event loop thread")
        if self.loop.is_running():
            return asyncio.run_coroutine_threadsafe(coro, self.loop).result(timeout)
        return asyncio.run(coro)                 # no running loop (CLI scripts)

    # -- LangSmith child runs (tool + LLM calls), PII masked
    def child(self, name: str, run_type: str, inputs: dict) -> Any:
        if self.trace is None:
            return None
        try:
            run = self.trace.create_child(name=name, run_type=run_type, inputs=tracing.mask_pii(inputs))
            run.post()
            return run
        except Exception as exc:  # noqa: BLE001 - tracing must never break the chat
            log.debug("LangSmith child run failed: %s", exc)
            return None

    @staticmethod
    def end(run: Any, outputs: dict | None = None, error: str | None = None) -> None:
        if run is None:
            return
        try:
            run.end(outputs=tracing.mask_pii(outputs or {}), error=error)
            run.patch()
        except Exception as exc:  # noqa: BLE001
            log.debug("LangSmith end failed: %s", exc)


def start_trace(run_id: str, name: str, inputs: dict, metadata: dict, tags: list[str]) -> Any:
    """Top-level LangSmith run for one agent turn (same run_id the UI sends feedback for)."""
    if not tracing.tracing_enabled():
        return None
    try:
        from langsmith.run_trees import RunTree
        run = RunTree(id=run_id, name=name, run_type="chain", inputs=tracing.mask_pii(inputs),
                      project_name=tracing.project_name(), client=tracing.client(),
                      extra={"metadata": metadata}, tags=tags)
        run.post()
        return run
    except Exception as exc:  # noqa: BLE001
        log.debug("LangSmith trace failed: %s", exc)
        return None
