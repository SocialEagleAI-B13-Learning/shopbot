"""A fake ShopBot API for UI tests (no server needed)."""
from __future__ import annotations


class FakeAPI:
    base_url = "http://fake"

    def __init__(self, reply=None, confirmation=None, options=None, fail=False, handoff=None):
        self.calls: list[tuple] = []
        self.reply = reply or "Here are our kurtis!"
        self.confirmation, self.options, self.fail = confirmation, options or [], fail
        self.feedback_sent: list[tuple] = []
        self.updated: list[tuple] = []
        self.pending_conf = None
        self.handoff_reply = handoff          # handoff state returned with the chat reply
        self.handoff_updates: list[dict] = [] # what /sessions/{id}/handoff returns, one per poll
        self.live: list[dict] = []

    # chat
    def health(self):
        return {"ok": True, "models": {"agent": "gpt-5.6-terra"}, "mcp_tools": 23}

    def chat_stream(self, message, session_id=None, language=None):
        from ui.api_client import APIError
        self.calls.append(("chat", message, session_id))
        self.languages = getattr(self, "languages", []) + [language]
        if self.fail:
            raise APIError("Cannot reach the ShopBot API at http://fake. Is it running?")
        sid = session_id or "web-test123"
        yield {"type": "start", "session_id": sid}
        yield {"type": "route", "agent": "order", "label": "🛍️ Order assistant"}
        yield {"type": "tool", "agent": "order-agent", "tool": "search_products", "label": "🔍 Searching products"}
        self.pending_conf = self.confirmation
        yield {"type": "reply", "session_id": sid, "reply": self.reply, "agent": "order-agent", "intent": "new_order",
               "language": "en", "needs_confirmation": bool(self.confirmation), "confirmation": self.confirmation,
               "options": self.options, "sources": ["Payments and Refunds > How long do refunds take?"],
               "tools_used": ["search_products"], "flags": [], "run_id": "run-12345678", "elapsed_ms": 1234,
               "handoff": self.handoff_reply}

    def confirm(self, session_id, approved):
        self.calls.append(("confirm", session_id, approved))
        self.pending_conf = None
        return {"session_id": session_id, "reply": "Order SB10017 placed!" if approved else "No problem.",
                "agent": "order-agent", "intent": "follow_up", "language": "en", "needs_confirmation": False,
                "confirmation": None, "options": [], "sources": [], "tools_used": [], "flags": [],
                "run_id": "run-87654321", "elapsed_ms": 900}

    def pending(self, session_id):
        return self.pending_conf

    def feedback(self, run_id, good, comment=None):
        self.feedback_sent.append((run_id, good))
        return {"ok": True}

    def reset(self, session_id):
        self.calls.append(("reset", session_id))

    # shop
    def cart(self, session_id):
        return {"items": [{"qty": 2, "name": "Classic Crew Neck Cotton T-Shirt", "color": "Black", "size": "L",
                           "line_total": 998}], "total": 1077, "shipping_fee": 79, "hint": "Add ₹1 more for free shipping!"}

    def order(self, order_id, email=None, phone=None):
        return {"order_id": order_id, "status": "Shipped", "eta": "Arriving between 09 Dec and 10 Dec",
                "courier": "DTDC", "tracking_number": "TRK1"}

    def products(self, q="", limit=6, **f):
        return [{"product_id": "KI01", "name": "Anarkali Printed Kurti", "color": "Mustard Yellow", "price": 1299,
                 "mrp": 1999, "discount_pct": 35, "sizes_in_stock": ["M", "L"]}]

    def catalog(self):
        return [{"product_id": "KI01", "name": "Anarkali Printed Kurti", "category": "Kurtis", "gender": "Women",
                 "color": "Mustard Yellow", "price": 1299},
                {"product_id": "TS01", "name": "Classic Crew Neck Cotton T-Shirt", "category": "T-Shirts",
                 "gender": "Men", "color": "Black", "price": 499}]

    def graph(self, product_id):
        return {"ok": True, "nodes": [
            {"id": f"Product:{product_id}", "label": "Product", "name": "Anarkali Printed Kurti", "price": 1299},
            {"id": "Product:AC03", "label": "Product", "name": "Oxidised Jhumka Earrings", "price": 399},
            {"id": "Occasion:Festive", "label": "Occasion", "name": "Festive"},
            {"id": "Customer:priya@example.com", "label": "Customer", "email": "priya@example.com"}],
            "edges": [{"source": f"Product:{product_id}", "target": "Product:AC03", "type": "PAIRS_WITH", "score": 2.8},
                      {"source": f"Product:{product_id}", "target": "Occasion:Festive", "type": "SUITS"},
                      {"source": "Customer:priya@example.com", "target": f"Product:{product_id}", "type": "BOUGHT",
                       "times": 1}]}

    def complete_the_look(self, product_id):
        return {"suggestions": [{"name": "Oxidised Jhumka Earrings", "price": 399, "why": "same ethnic style"}]}

    # live chat
    def handoff(self, session_id, since=0):
        self.calls.append(("handoff", session_id, since))
        return self.handoff_updates.pop(0) if self.handoff_updates else None

    def live_chats(self, admin_key, include_closed=False):
        return self.live

    def join_chat(self, admin_key, session_id, agent_name):
        self.calls.append(("join", session_id, agent_name))
        for c in self.live:
            if c["session_id"] == session_id:
                c["status"], c["agent_name"] = "connected", agent_name
        return {}

    def send_to_customer(self, admin_key, session_id, text, agent_name=None):
        self.calls.append(("send", session_id, text, agent_name))
        return {}

    def end_chat(self, admin_key, session_id, resolve_ticket=True, resolution=None):
        self.calls.append(("end", session_id, resolve_ticket, resolution))
        self.live = [c for c in self.live if c["session_id"] != session_id]
        return {}

    def resend_alert(self, admin_key, ticket_id):
        self.calls.append(("resend", ticket_id))
        return {"n8n": "sent", "delivered": True}

    # support
    def stats(self, admin_key):
        from ui.api_client import APIError
        if admin_key != "good-key":
            raise APIError("Missing or wrong X-Admin-Key header", 401)
        return {"active_sessions": 2, "requests": 40, "tickets": {"total": 2, "open": 1, "escalations": 1},
                "guardrails": {"prompt_injection": 3},
                "live_chats": {"waiting": sum(c["status"] == "waiting" for c in self.live),
                               "connected": sum(c["status"] == "connected" for c in self.live)}}

    def tickets(self, admin_key, status=None):
        return [{"ticket_id": "TKT1002", "priority": "High", "status": "Open", "customer_name": "Priya Raman",
                 "customer_email": "priya@example.com", "order_id": "SB10001", "category": "Escalation",
                 "channel": "Live chat", "assigned_to": "", "created_at": "2026-12-09 10:00"},
                {"ticket_id": "TKT1001", "priority": "Normal", "status": "Resolved", "customer_name": "Arjun Kumar",
                 "customer_email": "arjun@example.com", "order_id": "SB10003", "category": "Return",
                 "channel": "Email", "assigned_to": "Support Team", "created_at": "2026-12-08 18:20"}]

    def ticket(self, admin_key, ticket_id):
        t = next(t for t in self.tickets(admin_key) if t["ticket_id"] == ticket_id)
        return {**t, "message": "Saree arrived torn", "resolution": "", "session_id": "web-x",
                "history": [{"speaker": "Customer", "text": "my saree is torn"},
                            {"speaker": "ShopBot", "text": "Sorry! Ticket TKT1002 created."}]}

    def update_ticket(self, admin_key, ticket_id, **changes):
        self.updated.append((ticket_id, changes))
        return {"ticket_id": ticket_id, **changes}
