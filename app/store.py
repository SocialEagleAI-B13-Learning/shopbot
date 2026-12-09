"""ShopBot store operations - everything the Order agent can do, on top of store.xlsx.

Each public method returns plain dicts (easy to turn into MCP tool results) and raises
StoreError(code, message) when a business rule says no. The message is customer-friendly,
so the agent can show it directly.
"""
from __future__ import annotations

import re
from datetime import date
from pathlib import Path
from typing import Any

from rapidfuzz import fuzz

from app import rules_engine as R
from app.clock import now_iso, today
from app.config import rules, settings
from app.i18n import english_terms, price_limit, search_query
from app.excel_db import ExcelDB

CUR = rules["store"]["currency_symbol"]
LIMITS = rules["limits"]
EMAIL_RE = re.compile(r"^[\w.+-]+@[\w-]+(\.[\w-]+)+$")
PHONE_RE = re.compile(r"^[6-9]\d{9}$")
PIN_RE = re.compile(r"^[1-9]\d{5}$")


class StoreError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message

    def to_dict(self) -> dict:
        return {"ok": False, "error": self.code, "message": self.message}


def _money(x: float) -> str:
    return f"{CUR}{x:,.0f}"


SYNONYMS = {"tee": "tshirt", "tees": "tshirt", "tshirts": "tshirt", "sneaker": "shoe",
            "sneakers": "shoe", "sari": "saree", "saris": "saree", "pant": "jean", "pants": "jean",
            "denim": "jean", "frock": "frock", "ladies": "women", "womens": "women", "female": "women",
            "girls": "women", "gents": "men", "mens": "men", "male": "men", "boys": "men",
            "child": "kids", "children": "kids", "kid": "kids", "earring": "jhumka", "earrings": "jhumka",
            "grey": "grey", "gray": "grey"}
STOPWORDS = {"a", "an", "the", "for", "some", "any", "show", "me", "i", "want", "need", "with", "in",
             "of", "and", "or", "please", "buy", "get", "looking", "something", "under", "below"}
EXACT_WORDS = {"men", "women", "kids", "unisex"}


def _norm(text: str) -> str:
    """'T-shirt' / 'tshirt' / 'tees' all become 'tshirt' so search is forgiving."""
    return str(text).lower().replace("t-shirt", "tshirt").replace("t shirt", "tshirt").replace("-", " ")


def _tokens(text: str) -> list[str]:
    out = []
    for w in re.findall(r"[a-z0-9]+", _norm(text)):
        w = SYNONYMS.get(w, w)
        if w in STOPWORDS:
            continue
        if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]                      # jeans -> jean, shoes -> shoe
        out.append(w)
    return out


def _match_score(query_tokens: list[str], hay_tokens: list[str]) -> float:
    """Every query word must match some product word (typos allowed). Returns 0 if any word misses."""
    scores = []
    for q in query_tokens:
        if q in EXACT_WORDS:
            best = 100 if q in hay_tokens else 0
        else:
            best = max((fuzz.ratio(q, h) for h in hay_tokens), default=0)
            if any(len(q) >= 4 and h.startswith(q) for h in hay_tokens):
                best = max(best, 90)
        if best < 82:   # 82 keeps "kurti" (women) apart from "kurta" (men)
            return 0
        scores.append(best)
    return sum(scores) / len(scores) if scores else 0


def _clean_phone(phone: str) -> str:
    digits = re.sub(r"\D", "", str(phone))
    return digits[-10:] if len(digits) >= 10 else digits


def validate_card_last4(payment_mode: str, card_last4: str | None) -> str:
    """Only the last 4 digits are ever accepted - a full card number is refused."""
    if payment_mode != "Card":
        return ""
    raw = re.sub(r"\D", "", str(card_last4 or ""))
    if len(raw) >= 12:
        raise StoreError("card_number_rejected",
                         "For your safety, please never share your full card number. "
                         "Just the last 4 digits are enough.")
    if len(raw) != 4:
        raise StoreError("card_last4_required", "Please share only the last 4 digits of your card.")
    return f"XXXX-{raw}"


class Store:
    def __init__(self, path: Path | str | None = None):
        self.db = ExcelDB(path or settings.store_excel_path)

    # ================================================================ products
    @staticmethod
    def _group(rows: list[dict]) -> list[dict]:
        groups: dict[str, dict] = {}
        for r in rows:
            g = groups.setdefault(r["product_id"], {
                "product_id": r["product_id"], "name": r["name"], "category": r["category"],
                "gender": r["gender"], "color": r["color"], "price": r["price"], "mrp": r["mrp"],
                "discount_pct": round(100 * (r["mrp"] - r["price"]) / r["mrp"]) if r["mrp"] else 0,
                "tags": r["tags"], "description": r["description"],
                "returnable": R.is_returnable_item(r["category"], r["tags"]),
                "sizes_in_stock": [], "sizes_out_of_stock": [], "stock_by_size": {}})
            g["stock_by_size"][r["size"]] = int(r["stock"] or 0)
            (g["sizes_in_stock"] if int(r["stock"] or 0) > 0 else g["sizes_out_of_stock"]).append(r["size"])
        return list(groups.values())

    def search_products(self, query: str = "", category: str | None = None, gender: str | None = None,
                        color: str | None = None, size: str | None = None, max_price: float | None = None,
                        min_price: float | None = None, in_stock_only: bool = True, limit: int = 5) -> list[dict]:
        # Tamil / Hindi / Tanglish / Hinglish words -> catalogue English ("சிவப்பு புடவை" -> "red saree"),
        # and "1500க்குள்" / "1500 से कम" -> max_price=1500 when the caller didn't set one.
        if max_price is None:
            max_price = price_limit(query or "")
        query = search_query(query or "")
        category = " ".join(english_terms(category)) or category if category and not category.isascii() else category
        color = " ".join(english_terms(color)) or color if color and not color.isascii() else color
        with self.db.session() as s:
            rows = s.all("Products")
        products = self._group(rows)

        def keep(p: dict) -> bool:
            if category and not set(_tokens(category)) <= set(_tokens(p["category"])):
                return False
            if gender and gender.lower() not in {p["gender"].lower(), "unisex"} and p["gender"] != "Unisex":
                return False
            if color and not set(_tokens(color)) <= set(_tokens(p["color"])):
                return False
            if max_price is not None and p["price"] > max_price:
                return False
            if min_price is not None and p["price"] < min_price:
                return False
            if size and str(size).upper() not in {x.upper() for x in p["sizes_in_stock"]}:
                return False
            if in_stock_only and not p["sizes_in_stock"]:
                return False
            return True

        products = [p for p in products if keep(p)]
        q_tokens = _tokens(query)
        if q_tokens:
            scored = []
            for p in products:
                hay = _tokens(f"{p['name']} {p['color']} {p['category']} {p['gender']} {p['tags']}")
                if p["gender"] == "Unisex":
                    hay += ["men", "women"]
                score = _match_score(q_tokens, hay)
                if score:
                    scored.append((score, p))
            scored.sort(key=lambda x: (-x[0], x[1]["price"]))
            products = [p for _, p in scored]
        return products[:limit]

    def get_product(self, product_id: str) -> dict:
        with self.db.session() as s:
            rows = s.find("Products", product_id=product_id.upper())
        if not rows:
            raise StoreError("product_not_found", f"I couldn't find product {product_id}.")
        return self._group(rows)[0]

    def _variant(self, s, product_id: str, size: str) -> dict:
        rows = s.find("Products", product_id=str(product_id).upper())
        if not rows:
            raise StoreError("product_not_found", f"I couldn't find product {product_id}.")
        for r in rows:
            if str(r["size"]).replace(" ", "").upper() == str(size).replace(" ", "").upper():
                return r
        sizes = ", ".join(str(r["size"]) for r in rows)
        raise StoreError("invalid_size", f"{rows[0]['name']} comes in sizes: {sizes}.")

    def check_stock(self, product_id: str, size: str, qty: int = 1) -> dict:
        with self.db.session() as s:
            v = self._variant(s, product_id, size)
        stock = int(v["stock"] or 0)
        return {"product_id": v["product_id"], "sku": v["sku"], "name": v["name"], "size": v["size"],
                "available": stock >= qty, "stock": stock,
                "message": ("In stock" if stock >= qty else
                            "Out of stock" if stock == 0 else f"Only {stock} left")}

    # ================================================================ cart
    def add_to_cart(self, session_id: str, product_id: str, size: str, qty: int = 1) -> dict:
        if qty < 1:
            raise StoreError("invalid_qty", "Quantity must be at least 1.")
        with self.db.session(write=True) as s:
            v = self._variant(s, product_id, size)
            line = s.first("Cart", session_id=session_id, sku=v["sku"])
            new_qty = qty + (int(line["qty"]) if line else 0)
            self._check_line(v, new_qty)
            cart = s.find("Cart", session_id=session_id)
            if not line and sum(int(c["qty"]) for c in cart) + qty > LIMITS["max_items_per_order"]:
                raise StoreError("cart_full", f"A single order can have at most {LIMITS['max_items_per_order']} items.")
            if line:
                s.update("Cart", line["_row"], {"qty": new_qty, "added_at": now_iso()})
            else:
                s.insert("Cart", {"session_id": session_id, "sku": v["sku"], "product_id": v["product_id"],
                                  "name": v["name"], "size": v["size"], "color": v["color"], "qty": qty,
                                  "unit_price": v["price"], "added_at": now_iso()})
        cart = self.view_cart(session_id)
        cart["message"] = f"Added {qty} x {v['name']} ({v['color']}, {v['size']}) to your cart."
        return cart

    @staticmethod
    def _check_line(v: dict, qty: int) -> None:
        if qty > LIMITS["max_qty_per_item"]:
            raise StoreError("qty_limit", f"You can order at most {LIMITS['max_qty_per_item']} of the same item.")
        stock = int(v["stock"] or 0)
        if stock == 0:
            raise StoreError("out_of_stock", f"Sorry, {v['name']} in size {v['size']} is out of stock.")
        if qty > stock:
            raise StoreError("insufficient_stock", f"Only {stock} left of {v['name']} in size {v['size']}.")

    def view_cart(self, session_id: str, payment_mode: str = "UPI", express: bool = False) -> dict:
        with self.db.session() as s:
            lines = s.find("Cart", session_id=session_id)
        items = [{"product_id": l["product_id"], "sku": l["sku"], "name": l["name"], "size": l["size"],
                  "color": l["color"], "qty": int(l["qty"]), "unit_price": l["unit_price"],
                  "line_total": int(l["qty"]) * l["unit_price"]} for l in lines]
        subtotal = sum(i["line_total"] for i in items)
        totals = R.order_totals(subtotal, payment_mode, express) if items else \
            {"subtotal": 0, "shipping_fee": 0, "cod_fee": 0, "total": 0}
        gap = R.amount_for_free_shipping(subtotal) if items else 0
        return {"ok": True, "session_id": session_id, "items": items,
                "item_count": sum(i["qty"] for i in items), **totals,
                "free_shipping_gap": gap,
                "hint": f"Add {_money(gap)} more for free shipping!" if items and gap else ""}

    def update_cart_qty(self, session_id: str, product_id: str, size: str, qty: int) -> dict:
        with self.db.session(write=True) as s:
            v = self._variant(s, product_id, size)
            line = s.first("Cart", session_id=session_id, sku=v["sku"])
            if not line:
                raise StoreError("not_in_cart", f"{v['name']} ({v['size']}) is not in your cart.")
            if qty <= 0:
                s.delete("Cart", line["_row"])
            else:
                self._check_line(v, qty)
                s.update("Cart", line["_row"], {"qty": qty})
        return self.view_cart(session_id)

    def remove_from_cart(self, session_id: str, product_id: str, size: str) -> dict:
        return self.update_cart_qty(session_id, product_id, size, 0)

    def clear_cart(self, session_id: str) -> dict:
        with self.db.session(write=True) as s:
            for line in sorted(s.find("Cart", session_id=session_id), key=lambda r: -r["_row"]):
                s.delete("Cart", line["_row"])
        return self.view_cart(session_id)

    # ================================================================ orders
    @staticmethod
    def _validate_customer(c: dict) -> dict:
        name = str(c.get("name", "")).strip()
        email = str(c.get("email", "")).strip().lower()
        phone = _clean_phone(c.get("phone", ""))
        city = str(c.get("city", "")).strip().title()
        address = str(c.get("address", "")).strip()
        pincode = re.sub(r"\D", "", str(c.get("pincode", "")))
        missing = [k for k, v in {"name": name, "email": email, "phone": phone, "city": city,
                                  "address": address, "pincode": pincode}.items() if not v]
        if missing:
            raise StoreError("missing_details", "To place the order I still need your: " + ", ".join(missing) + ".")
        if not EMAIL_RE.match(email):
            raise StoreError("invalid_email", "That email address doesn't look right. Please check it.")
        if not PHONE_RE.match(phone):
            raise StoreError("invalid_phone", "Please share a valid 10-digit Indian mobile number.")
        if not PIN_RE.match(pincode):
            raise StoreError("invalid_pincode", "Please share a valid 6-digit PIN code.")
        return {"name": name, "email": email, "phone": phone, "city": city, "address": address,
                "pincode": pincode}

    @staticmethod
    def _next_order_id(s) -> str:
        prefix = rules["order_id"]["prefix"]
        nums = [int(str(o["order_id"])[len(prefix):]) for o in s.all("Orders")
                if str(o["order_id"]).startswith(prefix) and str(o["order_id"])[len(prefix):].isdigit()]
        return f"{prefix}{max(nums) + 1 if nums else rules['order_id']['start_number']}"

    def place_order(self, session_id: str, customer: dict, payment_mode: str,
                    card_last4: str | None = None, express: bool = False,
                    items: list[dict] | None = None) -> dict:
        """Create an order from `items` ([{product_id, size, qty}]) or, if None, from the cart."""
        if payment_mode not in rules["payment"]["modes"]:
            raise StoreError("invalid_payment", "Payment options: " + ", ".join(rules["payment"]["modes"]) + ".")
        card = validate_card_last4(payment_mode, card_last4)
        cust = self._validate_customer(customer)

        with self.db.session(write=True) as s:
            if items is None:
                cart = s.find("Cart", session_id=session_id)
                if not cart:
                    raise StoreError("empty_cart", "Your cart is empty. Tell me what you'd like to buy!")
                wanted = [{"product_id": c["product_id"], "size": c["size"], "qty": int(c["qty"])} for c in cart]
                from_cart = True
            else:
                wanted, from_cart = items, False
            if not wanted:
                raise StoreError("no_items", "Please tell me which items you'd like to order.")

            lines, merged = [], {}
            for w in wanted:
                v = self._variant(s, w["product_id"], w["size"])
                merged.setdefault(v["sku"], [v, 0])[1] += int(w.get("qty", 1))
            if sum(q for _, q in merged.values()) > LIMITS["max_items_per_order"]:
                raise StoreError("too_many_items", f"A single order can have at most {LIMITS['max_items_per_order']} items.")
            for v, qty in merged.values():
                if qty < 1:
                    raise StoreError("invalid_qty", "Quantity must be at least 1.")
                self._check_line(v, qty)
                lines.append((v, qty))

            subtotal = sum(v["price"] * q for v, q in lines)
            if subtotal < LIMITS["min_order_value"]:
                raise StoreError("below_minimum", f"Minimum order value is {_money(LIMITS['min_order_value'])}.")
            if payment_mode == "COD" and subtotal > rules["payment"]["cod"]["max_order_value"]:
                raise StoreError("cod_limit", f"Cash on Delivery is available up to "
                                 f"{_money(rules['payment']['cod']['max_order_value'])}. Please choose UPI, Card or Net Banking.")
            try:
                lo, hi = R.delivery_window(cust["city"], today(), express)
            except ValueError as exc:
                raise StoreError("express_unavailable", str(exc) + ".") from exc
            totals = R.order_totals(subtotal, payment_mode, express)
            order_id = self._next_order_id(s)

            for v, q in lines:
                s.update("Products", v["_row"], {"stock": int(v["stock"]) - q})
                s.insert("OrderItems", {
                    "order_id": order_id, "sku": v["sku"], "product_id": v["product_id"], "name": v["name"],
                    "category": v["category"], "size": v["size"], "color": v["color"], "qty": q,
                    "unit_price": v["price"], "line_total": v["price"] * q,
                    "returnable": "Yes" if R.is_returnable_item(v["category"], v["tags"]) else "No"})
            summary = "; ".join(f"{v['name']} ({v['color']}, {v['size']}) x{q}" for v, q in lines)
            s.insert("Orders", {
                "order_id": order_id, "customer_email": cust["email"], "customer_name": cust["name"],
                "phone": cust["phone"], "city": cust["city"], "address": cust["address"],
                "pincode": cust["pincode"], "zone": R.delivery_zone(cust["city"]), "items_summary": summary,
                "item_count": sum(q for _, q in lines), **totals, "payment_mode": payment_mode,
                "card_last4": card, "express": "Yes" if express else "No", "status": "Placed",
                "order_date": today().isoformat(), "expected_delivery_from": lo.isoformat(),
                "expected_delivery_to": hi.isoformat(), "updated_at": now_iso()})
            if not s.first("Customers", email=cust["email"]):
                s.insert("Customers", {"customer_id": f"C{len(s.all('Customers')) + 1:03d}", **cust,
                                       "preferred_language": "en", "created_at": now_iso()})
            if from_cart:
                for c in sorted(s.find("Cart", session_id=session_id), key=lambda r: -r["_row"]):
                    s.delete("Cart", c["_row"])

        eta = lo.strftime("%a, %d %b") if lo == hi else f"{lo:%d %b} - {hi:%d %b}"
        return {"ok": True, "order_id": order_id, "status": "Placed", "items": summary, **totals,
                "payment_mode": payment_mode, "card": card, "express": express,
                "expected_delivery_from": lo.isoformat(), "expected_delivery_to": hi.isoformat(),
                "message": f"Order {order_id} placed! Total {_money(totals['total'])} via {payment_mode}. "
                           f"Expected delivery: {eta}. A confirmation will be sent to {cust['email']}."}

    # ---------------------------------------------------------------- lookups
    def _verified_order(self, s, order_id: str, email: str | None, phone: str | None) -> dict:
        order = s.first("Orders", order_id=str(order_id).strip().upper())
        if not order:
            raise StoreError("order_not_found", f"I couldn't find an order with ID {order_id}. "
                             "Order IDs look like SB10001.")
        ok_email = email and str(email).strip().lower() == str(order["customer_email"]).lower()
        ok_phone = phone and _clean_phone(phone) == _clean_phone(order["phone"])
        if not (ok_email or ok_phone):
            # Same wording whether the order exists or not would be stricter; we keep a clear hint.
            raise StoreError("verification_failed", "For your privacy, please confirm the email or phone "
                             "number used for this order.")
        return order

    def get_order(self, order_id: str, email: str | None = None, phone: str | None = None) -> dict:
        with self.db.session() as s:
            o = self._verified_order(s, order_id, email, phone)
            items = s.find("OrderItems", order_id=o["order_id"])
        return self._order_view(o, items)

    def _order_view(self, o: dict, items: list[dict]) -> dict:
        status = o["status"]
        flow = R.FLOW
        idx = R.status_index(status)
        timeline = [{"step": st, "done": 0 <= idx and i <= idx} for i, st in enumerate(flow)]
        t = today()
        delivered = date.fromisoformat(o["delivered_date"]) if o["delivered_date"] else None
        item_views = []
        for it in items:
            view = {k: it[k] for k in ("sku", "product_id", "name", "size", "color", "qty", "unit_price",
                                       "returnable", "return_status")}
            if delivered and it["returnable"] == "Yes" and not it["return_status"]:
                view["return_until"] = R.return_deadline(delivered).isoformat()
                view["can_return"] = t <= R.return_deadline(delivered)
                view["exchange_until"] = R.exchange_deadline(delivered).isoformat()
                view["can_exchange"] = t <= R.exchange_deadline(delivered)
            else:
                view["can_return"] = view["can_exchange"] = False
            item_views.append(view)

        if status == "Delivered":
            eta = f"Delivered on {delivered:%d %b %Y}" if delivered else "Delivered"
        elif status == "Cancelled":
            eta = "This order was cancelled."
        else:
            lo = date.fromisoformat(o["expected_delivery_from"])
            hi = date.fromisoformat(o["expected_delivery_to"])
            if t > hi:
                eta = f"Running late - it was due by {hi:%d %b}. We'll prioritise it."
            elif lo == hi or status == "Out for Delivery":
                eta = "Arriving today!" if status == "Out for Delivery" or hi == t else f"Arriving on {hi:%a, %d %b}"
            else:
                eta = f"Arriving between {lo:%d %b} and {hi:%d %b}"
        return {"ok": True, "order_id": o["order_id"], "status": status, "eta": eta, "timeline": timeline,
                "customer_name": o["customer_name"], "city": o["city"], "items_summary": o["items_summary"],
                "items": item_views, "subtotal": o["subtotal"], "shipping_fee": o["shipping_fee"],
                "cod_fee": o["cod_fee"], "total": o["total"], "payment_mode": o["payment_mode"],
                "card": o["card_last4"], "order_date": o["order_date"],
                "expected_delivery_from": o["expected_delivery_from"],
                "expected_delivery_to": o["expected_delivery_to"], "delivered_date": o["delivered_date"],
                "courier": o["courier"], "tracking_number": o["tracking_number"],
                "refund_status": o["refund_status"], "can_cancel": R.can_cancel(status)}

    def list_orders(self, email: str) -> list[dict]:
        with self.db.session() as s:
            orders = s.find("Orders", customer_email=str(email).strip().lower())
        orders.sort(key=lambda o: o["order_date"], reverse=True)
        return [{"order_id": o["order_id"], "order_date": o["order_date"], "status": o["status"],
                 "items_summary": o["items_summary"], "total": o["total"]} for o in orders]

    # ---------------------------------------------------------------- after-sales
    def cancel_order(self, order_id: str, email: str | None = None, phone: str | None = None,
                     reason: str = "Changed my mind") -> dict:
        with self.db.session(write=True) as s:
            o = self._verified_order(s, order_id, email, phone)
            if o["status"] == "Cancelled":
                raise StoreError("already_cancelled", f"Order {o['order_id']} is already cancelled.")
            if not R.can_cancel(o["status"]):
                raise StoreError("cannot_cancel", f"Order {o['order_id']} is already {o['status']}, so it can't "
                                 f"be cancelled now. {rules['cancellation']['after_shipping']}.")
            for it in s.find("OrderItems", order_id=o["order_id"]):
                p = s.first("Products", sku=it["sku"])
                if p:
                    s.update("Products", p["_row"], {"stock": int(p["stock"]) + int(it["qty"])})
            refund = ("No payment was collected (Cash on Delivery)." if o["payment_mode"] == "COD"
                      else f"Refund of {_money(o['total'])} initiated - {R.refund_message(o['payment_mode'])}.")
            s.update("Orders", o["_row"], {"status": "Cancelled", "cancel_reason": reason,
                                           "refund_status": refund, "updated_at": now_iso()})
        return {"ok": True, "order_id": o["order_id"], "status": "Cancelled", "refund": refund,
                "message": f"Order {o['order_id']} has been cancelled. {refund}"}

    def _returnable_line(self, s, o: dict, product_id: str, size: str | None, window: str) -> tuple[dict, date]:
        if o["status"] != "Delivered" or not o["delivered_date"]:
            raise StoreError("not_delivered", f"Order {o['order_id']} is {o['status']}. Returns and exchanges "
                             "open once it is delivered.")
        lines = [i for i in s.find("OrderItems", order_id=o["order_id"])
                 if str(i["product_id"]).upper() == str(product_id).upper()
                 and (size is None or str(i["size"]).upper() == str(size).upper())]
        if not lines:
            raise StoreError("item_not_in_order", f"That item isn't part of order {o['order_id']}.")
        line = lines[0]
        if line["return_status"]:
            raise StoreError("already_requested", f"A {line['return_status'].lower()} request already exists for this item.")
        if line["returnable"] != "Yes":
            raise StoreError("not_returnable", f"{line['name']} is not eligible for return or exchange "
                             f"({line['category']} / final-sale items are non-returnable).")
        delivered = date.fromisoformat(o["delivered_date"])
        deadline = R.return_deadline(delivered) if window == "return" else R.exchange_deadline(delivered)
        if today() > deadline:
            days = rules["returns"]["return_window_days" if window == "return" else "exchange_window_days"]
            raise StoreError("window_closed", f"The {days}-day {window} window for this item ended on "
                             f"{deadline:%d %b %Y}.")
        return line, deadline

    def request_return(self, order_id: str, product_id: str, reason: str, size: str | None = None,
                       email: str | None = None, phone: str | None = None) -> dict:
        if not str(reason).strip():
            raise StoreError("reason_required", "Please tell me the reason for the return.")
        with self.db.session(write=True) as s:
            o = self._verified_order(s, order_id, email, phone)
            line, _ = self._returnable_line(s, o, product_id, size, "return")
            s.update("OrderItems", line["_row"], {"return_status": "Return Requested", "return_reason": reason})
            s.update("Orders", o["_row"], {"status": "Return Requested", "updated_at": now_iso(),
                                           "refund_status": "Refund after pickup - " + R.refund_message(o["payment_mode"])})
        pickup = R.add_business_days(today(), 2)
        return {"ok": True, "order_id": o["order_id"], "item": line["name"], "status": "Return Requested",
                "pickup_by": pickup.isoformat(),
                "message": f"Return requested for {line['name']} ({line['size']}). Free pickup by "
                           f"{pickup:%a, %d %b}. Refund: {R.refund_message(o['payment_mode'])}."}

    def request_exchange(self, order_id: str, product_id: str, new_size: str, size: str | None = None,
                         email: str | None = None, phone: str | None = None) -> dict:
        with self.db.session(write=True) as s:
            o = self._verified_order(s, order_id, email, phone)
            line, _ = self._returnable_line(s, o, product_id, size, "exchange")
            v = self._variant(s, product_id, new_size)
            if str(v["size"]).upper() == str(line["size"]).upper():
                raise StoreError("same_size", "That's the same size you already have. Which size would you like?")
            if int(v["stock"] or 0) < int(line["qty"]):
                raise StoreError("out_of_stock", f"Sorry, size {v['size']} is out of stock. I can process a return instead.")
            s.update("Products", v["_row"], {"stock": int(v["stock"]) - int(line["qty"])})
            s.update("OrderItems", line["_row"], {"return_status": "Exchange Requested",
                                                  "exchange_size": v["size"], "return_reason": "Size exchange"})
            s.update("Orders", o["_row"], {"status": "Exchange Requested", "updated_at": now_iso()})
        return {"ok": True, "order_id": o["order_id"], "item": line["name"], "from_size": line["size"],
                "to_size": v["size"], "status": "Exchange Requested",
                "message": f"Exchange booked: {line['name']} size {line['size']} -> {v['size']}. "
                           "We'll pick up the old one when we deliver the new one."}

    # ================================================================ tickets
    def create_ticket(self, session_id: str, message: str, category: str = "General",
                      customer_email: str = "", customer_name: str = "", order_id: str = "",
                      priority: str = "Normal", channel: str = "Chat") -> dict:
        if not str(message).strip():
            raise StoreError("message_required", "Please describe the issue so our team can help.")
        with self.db.session(write=True) as s:
            nums = [int(str(t["ticket_id"])[3:]) for t in s.all("Tickets") if str(t["ticket_id"])[3:].isdigit()]
            ticket_id = f"TKT{max(nums) + 1 if nums else 1001}"
            s.insert("Tickets", {"ticket_id": ticket_id, "created_at": now_iso(), "session_id": session_id,
                                 "customer_email": customer_email, "customer_name": customer_name,
                                 "order_id": order_id, "category": category, "priority": priority,
                                 "message": message, "status": "Open", "channel": channel,
                                 "assigned_to": "", "resolution": "", "updated_at": now_iso()})
        return {"ok": True, "ticket_id": ticket_id, "status": "Open",
                "message": f"Ticket {ticket_id} created. Our support team will reach out within "
                           f"{rules['escalation']['email_response_hours']} hours."}

    def update_ticket(self, ticket_id: str, status: str | None = None, assigned_to: str | None = None,
                      resolution: str | None = None) -> dict:
        allowed = {"Open", "In Progress", "Waiting on Customer", "Resolved", "Closed"}
        if status and status not in allowed:
            raise StoreError("invalid_status", "Ticket status must be one of: " + ", ".join(sorted(allowed)))
        with self.db.session(write=True) as s:
            t = s.first("Tickets", ticket_id=ticket_id)
            if not t:
                raise StoreError("ticket_not_found", f"Ticket {ticket_id} not found.")
            changes: dict[str, Any] = {"updated_at": now_iso()}
            if status:
                changes["status"] = status
            if assigned_to is not None:
                changes["assigned_to"] = assigned_to
            if resolution is not None:
                changes["resolution"] = resolution
            s.update("Tickets", t["_row"], changes)
        return self.get_ticket(ticket_id)

    def get_ticket(self, ticket_id: str) -> dict:
        with self.db.session() as s:
            t = s.first("Tickets", ticket_id=ticket_id)
        if not t:
            raise StoreError("ticket_not_found", f"Ticket {ticket_id} not found.")
        return {"ok": True, **{k: v for k, v in t.items() if k != "_row"}}

    def list_tickets(self, status: str | None = None) -> list[dict]:
        with self.db.session() as s:
            rows = s.find("Tickets", status=status) if status else s.all("Tickets")
        return [{k: v for k, v in r.items() if k != "_row"} for r in rows]
