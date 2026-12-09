"""Small HTTP client the Streamlit pages use to talk to the ShopBot API (port 8100)."""
from __future__ import annotations

import json
import os
from typing import Any, Iterator

import httpx


class APIError(Exception):
    def __init__(self, message: str, status: int = 0):
        super().__init__(message)
        self.message, self.status = message, status


def default_base_url() -> str:
    url = os.getenv("SHOPBOT_API_URL")
    if not url:
        try:
            from app.config import settings
            url = settings.api_base_url
        except Exception:  # noqa: BLE001
            url = "http://localhost:8100"
    return url.rstrip("/")


class ShopBotAPI:
    def __init__(self, base_url: str | None = None, timeout: float = 120.0):
        self.base_url = (base_url or default_base_url()).rstrip("/")
        self.client = httpx.Client(base_url=self.base_url, timeout=timeout)

    # ------------------------------------------------------------------ plumbing
    def _call(self, method: str, path: str, admin_key: str | None = None, **kwargs: Any) -> Any:
        headers = {"X-Admin-Key": admin_key} if admin_key else {}
        try:
            r = self.client.request(method, path, headers=headers, **kwargs)
        except httpx.ConnectError as exc:
            raise APIError(f"Cannot reach the ShopBot API at {self.base_url}. Is it running? "
                           "(python scripts/run_api.py)") from exc
        except httpx.TimeoutException as exc:
            raise APIError("The ShopBot API took too long to answer. Please try again.") from exc
        try:
            data = r.json()
        except ValueError:
            data = {}
        if r.status_code >= 400:
            msg = (data.get("message") or data.get("detail") or r.text) if isinstance(data, dict) else r.text
            raise APIError(str(msg), r.status_code)
        return data

    # ------------------------------------------------------------------ chat
    def health(self) -> dict:
        return self._call("GET", "/health")

    def chat(self, message: str, session_id: str | None = None, language: str | None = None) -> dict:
        return self._call("POST", "/chat", json={"message": message, "session_id": session_id, "language": language})

    def chat_stream(self, message: str, session_id: str | None = None,
                    language: str | None = None) -> Iterator[dict]:
        """Yields progress events, then {"type": "reply", ...}."""
        try:
            with self.client.stream("POST", "/chat/stream",
                                    json={"message": message, "session_id": session_id,
                                          "language": language}) as r:
                if r.status_code >= 400:
                    r.read()
                    detail = r.json().get("detail") if r.headers.get("content-type", "").startswith("application/json") else r.text
                    raise APIError(str(detail), r.status_code)
                for line in r.iter_lines():
                    if line.strip():
                        yield json.loads(line)
        except httpx.ConnectError as exc:
            raise APIError(f"Cannot reach the ShopBot API at {self.base_url}. Is it running? "
                           "(python scripts/run_api.py)") from exc

    def confirm(self, session_id: str, approved: bool) -> dict:
        return self._call("POST", "/confirm", json={"session_id": session_id, "approved": approved})

    def pending(self, session_id: str) -> dict | None:
        return self._call("GET", f"/sessions/{session_id}/pending").get("confirmation")

    def feedback(self, run_id: str, good: bool, comment: str | None = None) -> dict:
        return self._call("POST", "/feedback", json={"run_id": run_id, "good": good, "comment": comment})

    def history(self, session_id: str) -> list[dict]:
        return self._call("GET", f"/sessions/{session_id}/history")

    def reset(self, session_id: str) -> None:
        self._call("DELETE", f"/sessions/{session_id}")

    # ------------------------------------------------------------------ shop
    def products(self, q: str = "", limit: int = 6, **filters: Any) -> list[dict]:
        params = {"q": q, "limit": limit, **{k: v for k, v in filters.items() if v not in (None, "")}}
        return self._call("GET", "/products", params=params).get("results", [])

    def catalog(self) -> list[dict]:
        return self._call("GET", "/catalog")

    def product(self, product_id: str) -> dict:
        return self._call("GET", f"/products/{product_id}")

    def complete_the_look(self, product_id: str) -> dict:
        return self._call("GET", f"/products/{product_id}/complete-the-look")

    def graph(self, product_id: str) -> dict:
        return self._call("GET", f"/graph/products/{product_id}")

    def cart(self, session_id: str) -> dict:
        return self._call("GET", f"/cart/{session_id}")

    def order(self, order_id: str, email: str | None = None, phone: str | None = None) -> dict:
        return self._call("GET", f"/orders/{order_id}", params={k: v for k, v in
                                                                 {"email": email, "phone": phone}.items() if v})

    # ------------------------------------------------------------------ support team
    def tickets(self, admin_key: str, status: str | None = None) -> list[dict]:
        return self._call("GET", "/admin/tickets", admin_key, params={"status": status} if status else None)

    def ticket(self, admin_key: str, ticket_id: str) -> dict:
        return self._call("GET", f"/admin/tickets/{ticket_id}", admin_key)

    def update_ticket(self, admin_key: str, ticket_id: str, **changes: Any) -> dict:
        return self._call("PATCH", f"/admin/tickets/{ticket_id}", admin_key,
                          json={k: v for k, v in changes.items() if v is not None})

    def stats(self, admin_key: str) -> dict:
        return self._call("GET", "/admin/stats", admin_key)

    # ------------------------------------------------------------------ live chat with a person
    def handoff(self, session_id: str, since: int = 0) -> dict | None:
        return self._call("GET", f"/sessions/{session_id}/handoff", params={"since": since}).get("handoff")

    def live_chats(self, admin_key: str, include_closed: bool = False) -> list[dict]:
        return self._call("GET", "/admin/handoffs", admin_key, params={"include_closed": include_closed})

    def join_chat(self, admin_key: str, session_id: str, agent_name: str) -> dict:
        return self._call("POST", f"/admin/handoffs/{session_id}/join", admin_key, json={"agent_name": agent_name})

    def send_to_customer(self, admin_key: str, session_id: str, text: str, agent_name: str | None = None) -> dict:
        return self._call("POST", f"/admin/handoffs/{session_id}/messages", admin_key,
                          json={"text": text, "agent_name": agent_name})

    def end_chat(self, admin_key: str, session_id: str, resolve_ticket: bool = True,
                 resolution: str | None = None) -> dict:
        return self._call("POST", f"/admin/handoffs/{session_id}/close", admin_key,
                          json={"resolve_ticket": resolve_ticket, "resolution": resolution})

    def resend_alert(self, admin_key: str, ticket_id: str) -> dict:
        return self._call("POST", f"/admin/tickets/{ticket_id}/notify", admin_key)
