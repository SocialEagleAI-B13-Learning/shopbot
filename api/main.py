"""ShopBot API (FastAPI).

    uvicorn api.main:app --port 8100 --reload        # or: python scripts/run_api.py
    open http://localhost:8100/docs                   # interactive API docs

Startup (lifespan) builds everything ONCE and shares it with every request:
    MCP toolbox (in-process by default) -> Order + Support agents -> Manager (router + guardrails)

Customer endpoints:  /chat  /confirm  /feedback  /sessions/{id}/history  /products  /cart  /orders  /graph
Support endpoints:   /admin/tickets  /admin/stats            (need header  X-Admin-Key: <ADMIN_API_KEY>)
"""
from __future__ import annotations

import asyncio
import logging
import os
import secrets
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Awaitable, Callable

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from agents.base import AgentReply
from agents.llm import describe as describe_llm
from api.schemas import (AgentMessage, ChatRequest, ChatResponse, CloseRequest, ConfirmRequest, ErrorResponse,
                         FeedbackRequest, HistoryItem, JoinRequest, TicketUpdate)
from app.config import Settings
from app.excel_db import StoreBusyError
from app.store import Store, StoreError

log = logging.getLogger("shopbot.api")
VERSION = "1.0.0"

# A factory returns (manager, toolbox). Tests inject one with scripted LLMs.
Factory = Callable[[], Awaitable[tuple[Any, Any]]]


async def default_factory() -> tuple[Any, Any]:
    from agents.manager import ManagerAgent
    from agents.mcp_bridge import MCPToolbox
    settings = Settings()
    toolbox = await MCPToolbox(settings.mcp_transport, url=os.getenv("MCP_URL", "http://127.0.0.1:8001/mcp")).start()
    manager = await ManagerAgent(toolbox=toolbox).start()
    return manager, toolbox


def _status_for(code: str) -> int:
    if code.endswith("not_found"):
        return 404
    if code == "verification_failed":
        return 403
    return 400


def create_app(factory: Factory | None = None) -> FastAPI:
    settings = Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        t0 = time.perf_counter()
        manager, toolbox = await (factory or default_factory)()
        app.state.manager, app.state.toolbox = manager, toolbox
        app.state.store = Store(Path(os.getenv("STORE_EXCEL_PATH") or settings.store_excel_path))
        app.state.locks = {}
        app.state.started = time.time()
        app.state.requests = 0
        log.info("ShopBot API ready in %.1fs", time.perf_counter() - t0)
        yield
        await toolbox.close()

    app = FastAPI(title="ShopBot API", version=VERSION, lifespan=lifespan,
                  description="Multi-agent shopping assistant for an Indian fashion store: chat with the Manager, "
                              "which routes to the Order and Support agents (MCP tools, RAG, knowledge graph, "
                              "guardrails). Support-team endpoints need the `X-Admin-Key` header.",
                  responses={400: {"model": ErrorResponse}, 404: {"model": ErrorResponse}})
    app.add_middleware(CORSMiddleware, allow_origins=[o.strip() for o in settings.cors_origins.split(",") if o.strip()],
                       allow_methods=["*"], allow_headers=["*"])

    # ------------------------------------------------------------------ middleware & errors
    @app.middleware("http")
    async def timing(request: Request, call_next):
        start = time.perf_counter()
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        response = await call_next(request)
        response.headers["X-Response-Time-ms"] = str(int((time.perf_counter() - start) * 1000))
        response.headers["X-Request-ID"] = request_id
        if hasattr(request.app.state, "requests"):
            request.app.state.requests += 1
        return response

    @app.exception_handler(StoreError)
    async def store_error(_: Request, exc: StoreError):
        return JSONResponse(status_code=_status_for(exc.code), content=exc.to_dict())

    @app.exception_handler(StoreBusyError)
    async def busy_error(_: Request, exc: StoreBusyError):
        return JSONResponse(status_code=503, content={"ok": False, "error": "store_busy", "message": str(exc)})

    @app.exception_handler(Exception)
    async def unexpected(_: Request, exc: Exception):
        log.exception("Unhandled error: %s", exc)
        return JSONResponse(status_code=500, content={"ok": False, "error": "internal_error",
                                                      "message": "Something went wrong on our side. Please try again."})

    # ------------------------------------------------------------------ helpers
    def manager(request: Request):
        return request.app.state.manager

    def lock_for(request: Request, session_id: str) -> asyncio.Lock:
        return request.app.state.locks.setdefault(session_id, asyncio.Lock())

    def to_response(session_id: str, r: AgentReply, started: float) -> ChatResponse:
        return ChatResponse(session_id=session_id, reply=r.text, agent=r.agent, intent=r.intent, language=r.language,
                            needs_confirmation=r.needs_confirmation, confirmation=r.confirmation, options=r.options,
                            sources=r.sources, tools_used=r.tools_used, flags=r.flags, run_id=r.run_id,
                            handoff=r.handoff, elapsed_ms=int((time.perf_counter() - started) * 1000))

    async def require_admin(x_admin_key: str | None = Header(default=None)) -> None:
        expected = Settings().admin_api_key
        if not expected:
            raise HTTPException(503, detail="Support endpoints are disabled: set ADMIN_API_KEY in .env")
        if not x_admin_key or not secrets.compare_digest(x_admin_key, expected):
            raise HTTPException(401, detail="Missing or wrong X-Admin-Key header")

    async def mcp(request: Request, tool: str, args: dict, session_id: str | None = None) -> dict:
        result = await request.app.state.toolbox.call(tool, {k: v for k, v in args.items() if v is not None}, session_id)
        if result.get("ok") is False and result.get("error"):
            raise StoreError(result["error"], result.get("message", ""))
        return result

    # ------------------------------------------------------------------ health
    @app.get("/health", tags=["system"], summary="Is the API up, and are its parts ready?")
    async def health(request: Request) -> dict:
        st = request.app.state
        g = getattr(st.manager, "guardrails", None)
        return {"ok": True, "version": VERSION, "uptime_s": int(time.time() - st.started),
                "store": st.store.db.path.exists(), "mcp_tools": len(st.toolbox.names),
                "models": describe_llm(),
                "router": type(st.manager.classifier).__name__,
                "moderation": getattr(getattr(g, "moderator", None), "name", "none"),
                "active_sessions": len(st.manager.sessions)}

    # ------------------------------------------------------------------ chat
    @app.post("/chat", response_model=ChatResponse, tags=["chat"], summary="Send a customer message")
    async def chat(body: ChatRequest, request: Request) -> ChatResponse:
        session_id = body.session_id or f"web-{uuid.uuid4().hex[:12]}"
        started = time.perf_counter()
        async with lock_for(request, session_id):            # one message at a time per chat
            reply = await manager(request).chat(session_id, body.message, body.language)
        return to_response(session_id, reply, started)

    @app.post("/chat/stream", tags=["chat"],
              summary="Send a message and receive live progress events, then the reply (NDJSON stream)",
              description="Each line is JSON: `{type: route|thinking|tool, label}` while ShopBot works, then "
                          "`{type: reply, ...ChatResponse}`, or `{type: error, message}`.")
    async def chat_stream(body: ChatRequest, request: Request) -> StreamingResponse:
        import json

        from agents.events import EVENT_SINK
        session_id = body.session_id or f"web-{uuid.uuid4().hex[:12]}"
        started = time.perf_counter()

        async def events():
            queue: asyncio.Queue = asyncio.Queue()
            yield json.dumps({"type": "start", "session_id": session_id}) + "\n"
            async with lock_for(request, session_id):
                token = EVENT_SINK.set(queue.put_nowait)
                try:
                    task = asyncio.create_task(manager(request).chat(session_id, body.message, body.language))
                finally:
                    EVENT_SINK.reset(token)
                last_label = None
                while not task.done() or not queue.empty():
                    try:
                        event = await asyncio.wait_for(queue.get(), timeout=0.1)
                    except asyncio.TimeoutError:
                        continue
                    if event.get("label") != last_label:            # skip repeats like many "Thinking"
                        last_label = event.get("label")
                        yield json.dumps(event, ensure_ascii=False) + "\n"
                try:
                    reply = task.result()
                    payload = to_response(session_id, reply, started).model_dump()
                    yield json.dumps({"type": "reply", **payload}, ensure_ascii=False) + "\n"
                except Exception as exc:  # noqa: BLE001
                    log.exception("stream failed: %s", exc)
                    yield json.dumps({"type": "error", "message": "Something went wrong on our side. "
                                                                  "Please try again."}) + "\n"

        return StreamingResponse(events(), media_type="application/x-ndjson")

    @app.post("/confirm", response_model=ChatResponse, tags=["chat"],
              summary="Confirm or cancel the action waiting for approval (place / cancel order)")
    async def confirm(body: ConfirmRequest, request: Request) -> ChatResponse:
        started = time.perf_counter()
        async with lock_for(request, body.session_id):
            if not await manager(request).pending_confirmation(body.session_id):
                raise StoreError("nothing_pending", "There is nothing waiting for confirmation in this chat.")
            reply = await manager(request).confirm(body.session_id, body.approved)
        return to_response(body.session_id, reply, started)

    @app.get("/sessions/{session_id}/pending", tags=["chat"], summary="What is waiting for confirmation, if anything")
    async def pending(session_id: str, request: Request) -> dict:
        return {"session_id": session_id, "confirmation": await manager(request).pending_confirmation(session_id)}

    @app.post("/feedback", tags=["chat"], summary="Thumbs up / down for a reply (sent to LangSmith)")
    async def feedback(body: FeedbackRequest, request: Request) -> dict:
        sent = manager(request).feedback(AgentReply(text="", run_id=body.run_id), body.good, body.comment)
        return {"ok": True, "recorded_in_langsmith": sent}

    @app.get("/sessions/{session_id}/history", response_model=list[HistoryItem], tags=["chat"])
    async def history(session_id: str, request: Request) -> list[HistoryItem]:
        return [HistoryItem(speaker=s, text=t) for s, t in manager(request).history(session_id)]

    @app.delete("/sessions/{session_id}", tags=["chat"], summary="Forget a chat (start over)")
    async def reset(session_id: str, request: Request) -> dict:
        manager(request).reset(session_id)
        request.app.state.locks.pop(session_id, None)
        return {"ok": True}

    @app.get("/sessions/{session_id}/handoff", tags=["chat"],
             summary="Live chat with a support person: status and new messages (the chat page polls this)")
    async def handoff_state(session_id: str, request: Request, since: int = Query(default=0, ge=0)) -> dict:
        return {"session_id": session_id, "handoff": manager(request).handoff_state(session_id, since)}

    # ------------------------------------------------------------------ shop data (all through MCP tools)
    @app.get("/products", tags=["shop"], summary="Search the catalogue")
    async def products(request: Request, q: str = "", category: str | None = None, gender: str | None = None,
                       color: str | None = None, size: str | None = None, max_price: float | None = None,
                       limit: int = Query(default=8, ge=1, le=10)) -> dict:
        return await mcp(request, "search_products", {"query": q, "category": category, "gender": gender,
                                                      "color": color, "size": size, "max_price": max_price,
                                                      "limit": limit})

    @app.get("/catalog", tags=["shop"], summary="All products (id, name, category, price) - for pickers in the UI")
    async def catalog(request: Request) -> list[dict]:
        rows = request.app.state.store.search_products(in_stock_only=False, limit=10_000)
        return [{k: p[k] for k in ("product_id", "name", "category", "gender", "color", "price")} for p in rows]

    @app.get("/products/{product_id}", tags=["shop"])
    async def product(product_id: str, request: Request) -> dict:
        return await mcp(request, "get_product_details", {"product_id": product_id})

    @app.get("/products/{product_id}/complete-the-look", tags=["shop"])
    async def look(product_id: str, request: Request) -> dict:
        return await mcp(request, "complete_the_look", {"product_id": product_id})

    @app.get("/graph/products/{product_id}", tags=["shop"], summary="Knowledge-graph neighbourhood (for the graph view)")
    async def graph(product_id: str, request: Request) -> dict:
        from mcp_server.server import get_graph
        return get_graph().neighborhood(product_id)

    @app.get("/cart/{session_id}", tags=["shop"])
    async def cart(session_id: str, request: Request) -> dict:
        return await mcp(request, "view_cart", {}, session_id)

    @app.get("/orders/{order_id}", tags=["shop"], summary="Order status (needs the order's email or phone)")
    async def order(order_id: str, request: Request, email: str | None = None, phone: str | None = None) -> dict:
        if not email and not phone:
            raise StoreError("verification_failed", "Add ?email= or ?phone= used for the order.")
        return await mcp(request, "get_order_status", {"order_id": order_id, "email": email, "phone": phone})

    @app.get("/faq/search", tags=["shop"], summary="Search the FAQ directly")
    async def faq(request: Request, q: str = Query(min_length=2, max_length=300)) -> dict:
        return await request.app.state.toolbox.call("search_faq", {"query": q})

    # ------------------------------------------------------------------ support team
    @app.get("/admin/tickets", tags=["support team"], dependencies=[Depends(require_admin)])
    async def tickets(request: Request, status: str | None = None) -> list[dict]:
        rows = request.app.state.store.list_tickets(status)
        return sorted(rows, key=lambda t: str(t["created_at"]), reverse=True)

    @app.get("/admin/tickets/{ticket_id}", tags=["support team"], dependencies=[Depends(require_admin)])
    async def ticket(ticket_id: str, request: Request) -> dict:
        t = request.app.state.store.get_ticket(ticket_id)
        t["history"] = [HistoryItem(speaker=s, text=x).model_dump()
                        for s, x in manager(request).history(str(t.get("session_id", "")))]
        t["handoff"] = manager(request).handoff_state(str(t.get("session_id", "")))
        return t

    @app.patch("/admin/tickets/{ticket_id}", tags=["support team"], dependencies=[Depends(require_admin)])
    async def update_ticket(ticket_id: str, body: TicketUpdate, request: Request) -> dict:
        return request.app.state.store.update_ticket(ticket_id, body.status, body.assigned_to, body.resolution)

    # ------------------------------------------------------------------ live chats (human handoff)
    def _handoff_call(fn, *args):
        try:
            return fn(*args)
        except KeyError as exc:
            raise StoreError("handoff_not_found", str(exc).strip("'")) from exc
        except ValueError as exc:
            raise StoreError("handoff_closed", str(exc)) from exc

    @app.get("/admin/handoffs", tags=["support team"], dependencies=[Depends(require_admin)],
             summary="Live chats waiting for, or connected to, a support person")
    async def handoffs(request: Request, include_closed: bool = False) -> list[dict]:
        return manager(request).handoffs(include_closed)

    @app.post("/admin/handoffs/{session_id}/join", tags=["support team"], dependencies=[Depends(require_admin)])
    async def join(session_id: str, body: JoinRequest, request: Request) -> dict:
        state = _handoff_call(manager(request).join_handoff, session_id, body.agent_name)
        try:
            request.app.state.store.update_ticket(state["ticket_id"], status="In Progress", assigned_to=body.agent_name)
        except StoreError:
            pass
        return state

    @app.post("/admin/handoffs/{session_id}/messages", tags=["support team"], dependencies=[Depends(require_admin)])
    async def agent_message(session_id: str, body: AgentMessage, request: Request) -> dict:
        return _handoff_call(manager(request).agent_message, session_id, body.text, body.agent_name)

    @app.post("/admin/handoffs/{session_id}/close", tags=["support team"], dependencies=[Depends(require_admin)])
    async def close(session_id: str, body: CloseRequest, request: Request) -> dict:
        state = _handoff_call(manager(request).close_handoff, session_id)
        if body.resolve_ticket:
            request.app.state.store.update_ticket(state["ticket_id"], status="Resolved",
                                                  resolution=body.resolution or "Resolved in live chat")
        return state

    @app.post("/admin/tickets/{ticket_id}/notify", tags=["support team"], dependencies=[Depends(require_admin)],
              summary="Send (or re-send) the escalation email + Slack alert for a ticket")
    async def notify(ticket_id: str, request: Request) -> dict:
        ticket = request.app.state.store.get_ticket(ticket_id)
        history = manager(request).history(str(ticket.get("session_id", "")))
        return await asyncio.to_thread(manager(request).notifier.notify_escalation, ticket, history)

    @app.get("/admin/stats", tags=["support team"], dependencies=[Depends(require_admin)])
    async def stats(request: Request) -> dict:
        st = request.app.state
        tickets = st.store.list_tickets()
        g = getattr(st.manager, "guardrails", None)
        live = st.manager.handoffs() if hasattr(st.manager, "handoffs") else []
        return {"active_sessions": len(st.manager.sessions), "requests": st.requests,
                "live_chats": {"waiting": sum(h["status"] == "waiting" for h in live),
                               "connected": sum(h["status"] == "connected" for h in live)},
                "tickets": {"total": len(tickets),
                            "open": sum(t["status"] in {"Open", "In Progress"} for t in tickets),
                            "escalations": sum(t["category"] == "Escalation" for t in tickets)},
                "guardrails": g.stats() if g else {}}

    return app


app = create_app()
