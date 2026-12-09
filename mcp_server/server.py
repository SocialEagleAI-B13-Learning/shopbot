"""ShopBot MCP server - exposes the store as tools any MCP client / agent can use.

Run it:
    python -m mcp_server.server                 # stdio (agents launch it as a subprocess)
    python -m mcp_server.server --http          # HTTP at http://127.0.0.1:8001/mcp
    python -m mcp_server.server --http --port 9000

Every tool returns a dict. Business-rule failures never crash the agent: they come back as
{"ok": false, "error": "<code>", "message": "<customer-friendly text>"}.
"""
from __future__ import annotations

import argparse
import functools
import logging
import os
from pathlib import Path
from typing import Any, Callable, Literal

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations
from pydantic import BaseModel, Field

from app import rules_engine as R
from app.clock import today
from app.config import rules, settings
from app.excel_db import StoreBusyError
from app.store import Store, StoreError

log = logging.getLogger("shopbot.mcp")

INSTRUCTIONS = (
    "Tools for ShopBot, an Indian fashion store (prices in INR). "
    "Use search_products before adding items, always pass the exact product_id and size. "
    "Order lookups, cancellations and returns need the customer's email or phone for verification. "
    "Never ask for or pass a full card number - only the last 4 digits."
)

mcp = FastMCP("shopbot-store", instructions=INSTRUCTIONS, log_level="WARNING")

READ = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False)
WRITE = ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=False)
DESTRUCTIVE = ToolAnnotations(readOnlyHint=False, destructiveHint=True, idempotentHint=False, openWorldHint=False)

PaymentMode = Literal["UPI", "Card", "NetBanking", "COD"]

# ------------------------------------------------------------------ store access
_store: Store | None = None
_store_path: Path | None = None


def get_store() -> Store:
    """One Store per Excel path (the path can change in tests via STORE_EXCEL_PATH)."""
    global _store, _store_path
    path = Path(os.getenv("STORE_EXCEL_PATH") or settings.store_excel_path)
    if not path.is_absolute():
        path = Path(__file__).resolve().parent.parent / path
    if _store is None or path != _store_path:
        _store, _store_path = Store(path), path
    return _store


def safe(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Turn store errors into a friendly result instead of an exception."""
    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> dict[str, Any]:
        try:
            result = fn(*args, **kwargs)
            if isinstance(result, list):
                return {"ok": True, "count": len(result), "results": result}
            return result
        except StoreError as e:
            return e.to_dict()
        except StoreBusyError as e:
            return {"ok": False, "error": "store_busy", "message": str(e)}
        except FileNotFoundError:
            return {"ok": False, "error": "store_missing",
                    "message": "The store is not set up yet. Run: python scripts/seed_store.py"}
    return wrapper


# ------------------------------------------------------------------ knowledge graph access
_kg = None
_kg_path: Path | None = None


def get_graph(force_memory: bool = False):
    """Knowledge graph for the current store (Neo4j if configured and reachable, else in-memory)."""
    global _kg, _kg_path
    from app.knowledge_graph import open_graph
    from app.knowledge_graph.backends import MemoryGraph
    store = get_store()
    if force_memory or _kg is None or _kg_path != store.db.path:
        _kg = open_graph(store, backend=MemoryGraph() if force_memory else None)
        _kg_path = store.db.path
    return _kg


def with_graph(fn: Callable[..., dict]) -> dict:
    """Run a graph query; if Neo4j fails mid-demo, switch to the in-memory graph and retry once."""
    try:
        return fn(get_graph())
    except StoreError:
        raise
    except Exception as exc:  # noqa: BLE001
        if _kg is not None and _kg.backend_name == "memory":
            raise
        log.warning("Knowledge graph error (%s) - falling back to in-memory graph", exc)
        return fn(get_graph(force_memory=True))


# ------------------------------------------------------------------ FAQ index access
_faq = None
_faq_key: tuple | None = None


def get_faq_index():
    """FAQ vector index (built on first use; rebuilt automatically when docs/rules/embedder change)."""
    global _faq, _faq_key
    from rag.embeddings import get_embedder
    from rag.index import FAQIndex
    key = (os.getenv("CHROMA_DIR") or str(settings.chroma_dir), os.getenv("EMBEDDINGS_PROVIDER", "auto"))
    if _faq is None or key != _faq_key:
        _faq = FAQIndex(embedder=get_embedder())
        _faq.ensure_built()
        _faq_key = key
    return _faq


def _learn_from_order(result: dict, email: str, name: str) -> None:
    """Feed a new order into the graph so 'customers also bought' learns immediately."""
    if not result.get("ok"):
        return
    try:
        order = get_store().get_order(result["order_id"], email=email)
        if _kg is not None:
            _kg.record_order(email, name, [i["product_id"] for i in order["items"]])
    except Exception as exc:  # noqa: BLE001
        log.warning("Could not update graph after order: %s", exc)


class OrderLine(BaseModel):
    product_id: str = Field(description="Product ID from search_products, e.g. 'KI01'")
    size: str = Field(description="Exact size, e.g. 'M', '32', 'UK8', 'Free Size'")
    qty: int = Field(default=1, ge=1, le=5, description="Quantity (1-5)")


# ================================================================== catalogue
@mcp.tool(annotations=READ, structured_output=True)
@safe
def search_products(query: str = "", category: str | None = None, gender: str | None = None,
                    color: str | None = None, size: str | None = None, max_price: float | None = None,
                    min_price: float | None = None, limit: int = 5) -> dict[str, Any]:
    """Search the fashion catalogue. Use English keywords (translate Tamil/Hindi first).

    Examples: query='black tshirt'; query='kurti', max_price=1500; category='Sarees'; gender='Women'.
    Returns products with price, MRP, discount and the sizes in stock.
    Categories: T-Shirts, Shirts, Jeans, Kurtas, Kurtis, Ethnic Sets, Sarees, Dresses, Tops, Jackets,
    Kids Wear, Footwear, Accessories-Bags, Accessories-Watches, Accessories-Jewellery, Innerwear, Socks.
    """
    return get_store().search_products(query=query, category=category, gender=gender, color=color,
                                       size=size, max_price=max_price, min_price=min_price,
                                       limit=max(1, min(limit, 10)))


@mcp.tool(annotations=READ, structured_output=True)
@safe
def get_product_details(product_id: str) -> dict[str, Any]:
    """Full details of one product: description, price, all sizes with stock, returnable or not."""
    return {"ok": True, **get_store().get_product(product_id)}


@mcp.tool(annotations=READ, structured_output=True)
@safe
def check_stock(product_id: str, size: str, qty: int = 1) -> dict[str, Any]:
    """Check whether a product is available in a size and quantity."""
    return {"ok": True, **get_store().check_stock(product_id, size, qty)}


# ================================================================== cart
@mcp.tool(annotations=WRITE, structured_output=True)
@safe
def add_to_cart(session_id: str, product_id: str, size: str, qty: int = 1) -> dict[str, Any]:
    """Add an item to the customer's cart (merges with the same item already in the cart)."""
    return get_store().add_to_cart(session_id, product_id, size, qty)


@mcp.tool(annotations=READ, structured_output=True)
@safe
def view_cart(session_id: str, payment_mode: PaymentMode = "UPI", express: bool = False) -> dict[str, Any]:
    """Show the cart with subtotal, shipping, COD fee, total and how much more is needed for free shipping."""
    return get_store().view_cart(session_id, payment_mode, express)


@mcp.tool(annotations=WRITE, structured_output=True)
@safe
def update_cart_item(session_id: str, product_id: str, size: str, qty: int) -> dict[str, Any]:
    """Change the quantity of a cart item. qty=0 removes it."""
    return get_store().update_cart_qty(session_id, product_id, size, qty)


@mcp.tool(annotations=WRITE, structured_output=True)
@safe
def remove_from_cart(session_id: str, product_id: str, size: str) -> dict[str, Any]:
    """Remove one item from the cart."""
    return get_store().remove_from_cart(session_id, product_id, size)


@mcp.tool(annotations=DESTRUCTIVE, structured_output=True)
@safe
def clear_cart(session_id: str) -> dict[str, Any]:
    """Empty the whole cart. Only when the customer clearly asks."""
    return get_store().clear_cart(session_id)


# ================================================================== orders
@mcp.tool(annotations=READ, structured_output=True)
@safe
def get_delivery_estimate(city: str, express: bool = False) -> dict[str, Any]:
    """When would an order placed today reach this city? Also returns the delivery zone and fees."""
    try:
        lo, hi = R.delivery_window(city, today(), express)
    except ValueError as exc:
        raise StoreError("express_unavailable", str(exc) + ".") from exc
    ship = rules["shipping"]
    return {"ok": True, "city": city.title(), "zone": R.delivery_zone(city), "express": express,
            "earliest": lo.isoformat(), "latest": hi.isoformat(),
            "message": (f"Delivery to {city.title()} by {hi:%a, %d %b}" if lo == hi
                        else f"Delivery to {city.title()} between {lo:%d %b} and {hi:%d %b}"),
            "standard_fee": ship["standard_fee"], "free_shipping_above": ship["free_shipping_threshold"],
            "express_fee": ship["express_fee"]}


@mcp.tool(annotations=WRITE, structured_output=True)
@safe
def place_order(session_id: str, name: str, email: str, phone: str, city: str, address: str,
                pincode: str, payment_mode: PaymentMode, card_last4: str | None = None,
                express: bool = False, items: list[OrderLine] | None = None) -> dict[str, Any]:
    """Place an order. ONLY call after the customer has confirmed the items, total and address.

    - items: leave empty to order everything in the cart, or pass lines to order directly.
    - payment_mode 'Card' needs card_last4 (exactly 4 digits). Never pass a full card number.
    - COD is allowed up to Rs 5,000. Express delivery only in metro cities.
    """
    lines = [i.model_dump() if isinstance(i, OrderLine) else dict(i) for i in items] if items else None
    customer = {"name": name, "email": email, "phone": phone, "city": city, "address": address,
                "pincode": pincode}
    result = get_store().place_order(session_id, customer, payment_mode, card_last4, express, lines)
    _learn_from_order(result, email, name)
    return result


@mcp.tool(annotations=READ, structured_output=True)
@safe
def get_order_status(order_id: str, email: str | None = None, phone: str | None = None) -> dict[str, Any]:
    """Status, delivery ETA, tracking, timeline and return/cancel eligibility of an order.

    Needs the email OR phone used for the order (privacy check)."""
    return get_store().get_order(order_id, email=email, phone=phone)


@mcp.tool(annotations=READ, structured_output=True)
@safe
def list_my_orders(email: str) -> dict[str, Any]:
    """List a customer's orders (newest first) by their email."""
    return get_store().list_orders(email)


@mcp.tool(annotations=DESTRUCTIVE, structured_output=True)
@safe
def cancel_order(order_id: str, reason: str = "Changed my mind", email: str | None = None,
                 phone: str | None = None) -> dict[str, Any]:
    """Cancel an order (allowed until it is Packed). Confirm with the customer before calling."""
    return get_store().cancel_order(order_id, email=email, phone=phone, reason=reason)


@mcp.tool(annotations=WRITE, structured_output=True)
@safe
def request_return(order_id: str, product_id: str, reason: str, size: str | None = None,
                   email: str | None = None, phone: str | None = None) -> dict[str, Any]:
    """Request a return for a delivered item (7-day window; some categories are non-returnable)."""
    return get_store().request_return(order_id, product_id, reason, size=size, email=email, phone=phone)


@mcp.tool(annotations=WRITE, structured_output=True)
@safe
def request_exchange(order_id: str, product_id: str, new_size: str, size: str | None = None,
                     email: str | None = None, phone: str | None = None) -> dict[str, Any]:
    """Exchange a delivered item for another size (10-day window)."""
    return get_store().request_exchange(order_id, product_id, new_size, size=size, email=email, phone=phone)


# ================================================================== knowledge graph (recommendations)
@mcp.tool(annotations=READ, structured_output=True)
@safe
def complete_the_look(product_id: str, limit: int = 3, max_price: float | None = None) -> dict[str, Any]:
    """Items that complete an outfit with this product (from the product knowledge graph), in stock now.

    Use after a customer adds something to the cart, e.g. kurti -> jhumkas + Kolhapuri chappals.
    Each suggestion has a 'why' explaining the match (style, occasion, colour)."""
    return with_graph(lambda kg: kg.complete_the_look(product_id, max(1, min(limit, 5)), max_price))


@mcp.tool(annotations=READ, structured_output=True)
@safe
def customers_also_bought(product_id: str, limit: int = 3) -> dict[str, Any]:
    """Products that other customers bought together with this one (from real orders in the graph)."""
    return with_graph(lambda kg: kg.customers_also_bought(product_id, max(1, min(limit, 5))))


@mcp.tool(annotations=READ, structured_output=True)
@safe
def shop_by_occasion(occasion: str, gender: str | None = None, budget: float | None = None,
                     limit: int = 6) -> dict[str, Any]:
    """Outfit ideas for an occasion: Wedding, Festive (Diwali, Pongal...), Office, Party, Casual, Winter.

    Free text works ('cousin's wedding', 'diwali', 'ooty trip'). gender: Men / Women / Kids.
    budget: maximum total in rupees. Returns matching items plus a ready outfit within the budget."""
    return with_graph(lambda kg: kg.shop_by_occasion(occasion, gender, budget, max(1, min(limit, 10))))


@mcp.tool(annotations=READ, structured_output=True)
@safe
def recommend_for_me(email: str, phone: str | None = None, limit: int = 4) -> dict[str, Any]:
    """Personal picks based on the customer's past orders. Purchase history is used only when the
    phone number matches the account; otherwise returns bestsellers."""
    return with_graph(lambda kg: kg.recommend_for_me(email, phone, max(1, min(limit, 6))))


# ================================================================== FAQ (RAG)
@mcp.tool(annotations=READ, structured_output=True)
def search_faq(query: str, k: int = 3) -> dict[str, Any]:
    """Search ShopBot's FAQ / policy documents (shipping, returns, payments, refunds, cancellation, sizes,
    product care, privacy, support). Pass the question in ENGLISH (translate first).

    Returns the best matching passages with their source. If answer_found is false, do NOT guess -
    offer to connect the customer with the support team."""
    try:
        return get_faq_index().search(query, k=max(1, min(k, 5)))
    except Exception as exc:  # noqa: BLE001
        log.warning("FAQ search failed: %s", exc)
        return {"ok": False, "error": "faq_unavailable", "answer_found": False, "results": [], "sources": [],
                "message": "The help documents are temporarily unavailable. Offer to connect the customer "
                           "with the support team."}


# ================================================================== policies & tickets
POLICY_TOPICS = Literal["shipping", "returns", "payment", "cancellation", "refunds", "support", "all"]


@mcp.tool(annotations=READ, structured_output=True)
@safe
def get_store_policies(topic: POLICY_TOPICS = "all") -> dict[str, Any]:
    """Exact store rules (numbers straight from config): shipping, returns, payment, cancellation,
    refunds, support hours. Use these instead of guessing."""
    data = {
        "shipping": rules["shipping"], "returns": rules["returns"],
        "payment": {"modes": rules["payment"]["modes"], "cod": rules["payment"]["cod"]},
        "cancellation": rules["cancellation"], "refunds": rules["refunds"],
        "support": {"hours": rules["store"]["support_hours"], **rules["escalation"]},
    }
    return {"ok": True, "topic": topic, "policies": data if topic == "all" else {topic: data[topic]}}


@mcp.tool(annotations=WRITE, structured_output=True)
@safe
def create_support_ticket(session_id: str, message: str, category: str = "General", email: str = "",
                          name: str = "", order_id: str = "",
                          priority: Literal["Low", "Normal", "High", "Urgent"] = "Normal",
                          channel: Literal["Chat", "Live chat", "Email", "Phone"] = "Chat") -> dict[str, Any]:
    """Log an issue for the human support team (complaints, damaged items, payment problems).

    Use category="Escalation" and channel="Live chat" when the customer wants to talk to a person."""
    return get_store().create_ticket(session_id, message, category, email, name, order_id, priority, channel)


@mcp.tool(annotations=READ, structured_output=True)
@safe
def get_ticket_status(ticket_id: str) -> dict[str, Any]:
    """Check the status of a support ticket, e.g. TKT1002."""
    return get_store().get_ticket(ticket_id)


# ================================================================== resources
@mcp.resource("shopbot://policies", mime_type="application/json")
def policies_resource() -> dict[str, Any]:
    """All store policies as JSON."""
    return get_store_policies("all")


# ================================================================== entry point
def main() -> None:
    ap = argparse.ArgumentParser(description="ShopBot MCP server")
    ap.add_argument("--http", action="store_true", help="serve over streamable HTTP instead of stdio")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8001)
    args = ap.parse_args()
    if args.http:
        mcp.settings.host, mcp.settings.port = args.host, args.port
        print(f"ShopBot MCP server on http://{args.host}:{args.port}/mcp")
        mcp.run("streamable-http")
    else:
        mcp.run("stdio")


if __name__ == "__main__":
    main()
