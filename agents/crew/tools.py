"""ShopBot's MCP tools as CrewAI tools.

Every tool call still goes through the MCP server (agents/mcp_bridge.py), exactly as in the LangGraph version:
  - session_id is hidden from the model and injected from the app (the model can't see someone else's cart)
  - place_order / cancel_order never run directly: the tool builds the confirmation card and ENDS the agent's
    turn (CrewAI result_as_answer). The order is only placed after the customer taps Confirm.
"""
from __future__ import annotations

import json
from typing import Any, Literal, Optional

from crewai.tools import BaseTool
from pydantic import BaseModel, ConfigDict, Field, create_model

from agents.crew.run_context import RunContext
from agents.events import TOOL_LABELS
from agents.mcp_bridge import HIDDEN_ARGS

_TYPES = {"string": str, "integer": int, "number": float, "boolean": bool, "object": dict}


# ----------------------------------------------------------------------------- JSON schema -> pydantic
def _type_of(prop: dict, defs: dict, models: dict, name: str) -> Any:
    if "$ref" in prop:
        ref = prop["$ref"].split("/")[-1]
        if ref not in models:
            models[ref] = model_from_schema(ref, defs[ref], defs, models)
        return models[ref]
    if "anyOf" in prop:
        options = [o for o in prop["anyOf"] if o.get("type") != "null"]
        inner = _type_of(options[0], defs, models, name) if options else Any
        return Optional[inner] if len(options) < len(prop["anyOf"]) else inner
    if "enum" in prop:
        return Literal[tuple(prop["enum"])]
    if prop.get("type") == "array":
        return list[_type_of(prop.get("items", {}), defs, models, name)] if prop.get("items") else list
    return _TYPES.get(prop.get("type", ""), Any)


def model_from_schema(name: str, schema: dict, defs: dict | None = None, models: dict | None = None) -> type[BaseModel]:
    """MCP input schema -> pydantic model (minus the hidden session_id), for CrewAI's args_schema."""
    defs = {**(defs or {}), **schema.get("$defs", {})}
    models = {} if models is None else models
    required = set(schema.get("required", []))
    fields: dict[str, Any] = {}
    for prop_name, prop in schema.get("properties", {}).items():
        if prop_name in HIDDEN_ARGS:
            continue
        typ = _type_of(prop, defs, models, prop_name)
        extra = {k: prop[k] for k in ("minimum", "maximum") if k in prop}
        if prop_name in required:
            default: Any = ...
        else:
            default = prop.get("default")
        fields[prop_name] = (typ, Field(default, description=prop.get("description") or prop.get("title"),
                                        json_schema_extra=extra or None))
    model_name = name if name[:1].isupper() else "".join(p.title() for p in name.split("_")) + "Args"
    return create_model(model_name, __config__=ConfigDict(extra="ignore"), **fields)


# ----------------------------------------------------------------------------- the tool
class MCPCrewTool(BaseTool):
    """One MCP tool, bound to one customer turn (RunContext)."""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    mcp_name: str
    ctx: Any = None                      # RunContext
    needs_confirmation: bool = False

    def _run(self, **kwargs: Any) -> str:                     # CrewAI's worker thread
        return self.ctx.run(self._arun(**kwargs))

    async def _arun(self, **kwargs: Any) -> str:
        ctx: RunContext = self.ctx
        args = {k: _plain(v) for k, v in kwargs.items() if v is not None}
        ctx.tools_used.append(self.mcp_name)
        ctx.emit({"type": "tool", "agent": ctx.agent, "tool": self.mcp_name,
                  "label": TOOL_LABELS.get(self.mcp_name, "🔧 Working")})
        run = ctx.child(self.mcp_name, "tool", {"args": args})
        if self.needs_confirmation:
            calls = (ctx.pending or {}).get("calls", []) + [
                {"name": self.mcp_name, "args": args, "id": f"call_{len(ctx.tools_used)}"}]
            payload = await ctx.confirm_builder(ctx.toolbox, calls, ctx.session_id)
            ctx.pending = {"calls": calls, "payload": payload}
            RunContext.end(run, {"status": "awaiting_confirmation"})
            return payload["summary"]                           # becomes the reply (result_as_answer)
        try:
            result = await ctx.toolbox.call(self.mcp_name, args, session_id=ctx.session_id)
        except Exception as exc:  # noqa: BLE001 - the model gets an error it can explain to the customer
            result = {"ok": False, "error": "tool_failed", "message": f"{type(exc).__name__}: {exc}"[:300]}
        record(ctx, self.mcp_name, result)
        RunContext.end(run, result if isinstance(result, dict) else {"result": result})
        return json.dumps(result, ensure_ascii=False, default=str)


def record(ctx: RunContext, name: str, result: Any) -> None:
    data = result if isinstance(result, dict) else {}
    ctx.events.append({"tool": name, "ok": data.get("ok", True), "error": data.get("error"),
                       "message": data.get("message", "")})
    ctx.sources += [s for s in data.get("sources", []) if s not in ctx.sources]


def _plain(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(exclude_none=True)
    if isinstance(value, list):
        return [_plain(v) for v in value]
    return value


class ToolFactory:
    """Builds the pydantic schemas once, then fresh tool objects per turn."""

    def __init__(self, toolbox: Any, names: list[str], confirm: set[str] | frozenset = frozenset()):
        missing = [n for n in names if n not in toolbox._mcp_tools]
        if missing:
            raise KeyError(f"MCP server has no tools named {missing}")
        self.specs = []
        for n in names:
            t = toolbox._mcp_tools[n]
            self.specs.append((n, t.description or n, model_from_schema(n, t.inputSchema), n in confirm))

    def tools(self, ctx: RunContext) -> list[MCPCrewTool]:
        return [MCPCrewTool(name=n, description=desc, args_schema=schema, mcp_name=n, ctx=ctx,
                            needs_confirmation=confirm, result_as_answer=confirm)
                for n, desc, schema, confirm in self.specs]
