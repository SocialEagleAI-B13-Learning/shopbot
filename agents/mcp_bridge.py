"""Connects agents to the ShopBot MCP server and turns its tools into LangChain tools.

Why not use the MCP tools as-is?
  The cart and order tools need a `session_id`. If the LLM had to pass it, it could forget it or
  invent one (and see someone else's cart). So we REMOVE session_id from the schema the LLM sees and
  inject the real one from the app at call time (config["configurable"]["session_id"]).

Usage:
    toolbox = MCPToolbox()                 # stdio: starts mcp_server as a subprocess
    toolbox = MCPToolbox("http")           # connects to a running server (--http)
    toolbox = MCPToolbox("memory")         # server inside this process (tests, single-process deploy)
    await toolbox.start()
    tools = toolbox.tools(ORDER_TOOLS)
    ...
    await toolbox.close()
"""
from __future__ import annotations

import asyncio
import copy
import json
import os
import sys
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any, Iterable

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, StructuredTool
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = Path(__file__).resolve().parent.parent
HIDDEN_ARGS = {"session_id"}


def _strip_hidden(schema: dict) -> dict:
    s = copy.deepcopy(schema)
    for arg in HIDDEN_ARGS:
        s.get("properties", {}).pop(arg, None)
        if arg in s.get("required", []):
            s["required"] = [r for r in s["required"] if r != arg]
    return s


class MCPToolbox:
    def __init__(self, transport: str = "stdio", url: str = "http://127.0.0.1:8001/mcp",
                 env: dict[str, str] | None = None):
        self.transport = transport
        self.url = url
        self.env = env or {}
        self.session: ClientSession | None = None
        self._mcp_tools: dict[str, Any] = {}

    # ------------------------------------------------------------ lifecycle
    # The connection is opened AND closed inside one background task. MCP uses anyio task groups,
    # which must exit in the task that entered them - this keeps start()/close() safe to call from
    # different tasks (FastAPI startup/shutdown, pytest fixtures, Streamlit reruns).
    async def start(self) -> "MCPToolbox":
        if self.transport not in {"stdio", "http", "memory"}:
            raise ValueError(f"Unknown transport {self.transport!r}")
        self._ready, self._closing = asyncio.Event(), asyncio.Event()
        self._error: BaseException | None = None
        self._runner = asyncio.create_task(self._hold_connection())
        await self._ready.wait()
        if self._error:
            await self._runner
            raise self._error
        return self

    async def _hold_connection(self) -> None:
        try:
            async with AsyncExitStack() as stack:
                await self._connect(stack)
                self._mcp_tools = {t.name: t for t in (await self.session.list_tools()).tools}
                self._ready.set()
                await self._closing.wait()
        except BaseException as exc:  # noqa: BLE001
            if not self._ready.is_set():
                self._error = exc
                self._ready.set()
            elif not isinstance(exc, asyncio.CancelledError):
                raise
        finally:
            self.session = None

    async def _connect(self, stack: AsyncExitStack) -> None:
        if self.transport == "stdio":
            params = StdioServerParameters(
                command=sys.executable, args=["-m", "mcp_server.server"], cwd=str(ROOT),
                env={**os.environ, "PYTHONPATH": str(ROOT), **self.env})
            read, write = await stack.enter_async_context(stdio_client(params))
        elif self.transport == "http":
            from mcp.client.streamable_http import streamablehttp_client
            read, write, _ = await stack.enter_async_context(streamablehttp_client(self.url))
        else:
            # Same MCP protocol, but the server runs inside this process (fast; used by tests)
            from mcp.shared.memory import create_connected_server_and_client_session
            from mcp_server.server import mcp as server
            self.session = await stack.enter_async_context(
                create_connected_server_and_client_session(server._mcp_server))
            return
        self.session = await stack.enter_async_context(ClientSession(read, write))
        await self.session.initialize()

    async def close(self) -> None:
        runner = getattr(self, "_runner", None)
        if runner and not runner.done():
            self._closing.set()
            await runner

    async def __aenter__(self) -> "MCPToolbox":
        return await self.start()

    async def __aexit__(self, *exc: Any) -> None:
        await self.close()

    # ------------------------------------------------------------ calling
    @property
    def names(self) -> list[str]:
        return list(self._mcp_tools)

    async def call(self, name: str, args: dict[str, Any], session_id: str | None = None) -> dict:
        """Call an MCP tool directly (used by agents and by code, e.g. to show the cart)."""
        if self.session is None:
            raise RuntimeError("MCPToolbox not started")
        tool = self._mcp_tools[name]
        args = dict(args)
        if "session_id" in tool.inputSchema.get("properties", {}):
            if not session_id:
                raise ValueError(f"{name} needs a session_id")
            args["session_id"] = session_id
        result = await self.session.call_tool(name, args)
        if result.isError:
            text = result.content[0].text if result.content else "Tool error"
            return {"ok": False, "error": "invalid_arguments", "message": text[:500]}
        if result.structuredContent is not None:
            return result.structuredContent
        try:
            return json.loads(result.content[0].text)
        except Exception:  # noqa: BLE001
            return {"ok": True, "text": result.content[0].text if result.content else ""}

    def tools(self, include: Iterable[str] | None = None) -> list[BaseTool]:
        """LangChain tools for the LLM, with session_id hidden and injected automatically."""
        wanted = list(include) if include else self.names
        missing = [n for n in wanted if n not in self._mcp_tools]
        if missing:
            raise KeyError(f"MCP server has no tools named {missing}")
        return [self._make_tool(self._mcp_tools[n]) for n in wanted]

    def _make_tool(self, mcp_tool: Any) -> BaseTool:
        name = mcp_tool.name

        async def _run(config: RunnableConfig, **kwargs: Any) -> str:
            session_id = (config or {}).get("configurable", {}).get("session_id")
            result = await self.call(name, kwargs, session_id=session_id)
            return json.dumps(result, ensure_ascii=False, default=str)

        return StructuredTool.from_function(
            coroutine=_run, name=name, description=mcp_tool.description or name,
            args_schema=_strip_hidden(mcp_tool.inputSchema))
