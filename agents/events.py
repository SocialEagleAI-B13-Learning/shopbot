"""Live progress events ("🔍 Searching products…") for the streaming chat endpoint.

The API sets EVENT_SINK for one request; agents attach ProgressHandler to their run, which turns
LangChain callbacks into small events. Nothing happens when no sink is set (CLI, tests, plain /chat).
"""
from __future__ import annotations

from contextvars import ContextVar
from typing import Any, Callable

from langchain_core.callbacks import BaseCallbackHandler

EVENT_SINK: ContextVar[Callable[[dict], None] | None] = ContextVar("shopbot_event_sink", default=None)

TOOL_LABELS = {
    "search_products": "🔍 Searching products", "get_product_details": "📄 Reading product details",
    "check_stock": "📦 Checking stock", "add_to_cart": "🛒 Adding to your cart", "view_cart": "🛒 Checking your cart",
    "update_cart_item": "🛒 Updating your cart", "remove_from_cart": "🛒 Updating your cart",
    "clear_cart": "🛒 Clearing your cart", "get_delivery_estimate": "🚚 Checking delivery dates",
    "place_order": "🧾 Placing your order", "get_order_status": "🚚 Checking your order",
    "list_my_orders": "📋 Finding your orders", "cancel_order": "❌ Cancelling the order",
    "request_return": "↩️ Booking the return", "request_exchange": "🔄 Booking the exchange",
    "get_store_policies": "📋 Checking store policies", "create_support_ticket": "🙋 Creating a support ticket",
    "get_ticket_status": "🎫 Checking your ticket", "complete_the_look": "✨ Finding matching items",
    "customers_also_bought": "🛍️ Checking what others bought", "shop_by_occasion": "👗 Styling an outfit",
    "recommend_for_me": "⭐ Picking items for you", "search_faq": "📚 Searching our help articles",
}
AGENT_LABELS = {"order": "🛍️ Order assistant", "support": "🛟 Support assistant", "manager": "🤖 ShopBot"}


def emit(event: dict) -> None:
    sink = EVENT_SINK.get()
    if sink:
        try:
            sink(event)
        except Exception:  # noqa: BLE001 - progress must never break the chat
            pass


class ProgressHandler(BaseCallbackHandler):
    """Forwards tool starts and model calls to the sink it was created with."""

    def __init__(self, sink: Callable[[dict], None], agent: str):
        self.sink, self.agent = sink, agent

    def on_tool_start(self, serialized: dict[str, Any] | None, input_str: str, **kwargs: Any) -> None:
        name = (serialized or {}).get("name") or kwargs.get("name") or "tool"
        self.sink({"type": "tool", "agent": self.agent, "tool": name, "label": TOOL_LABELS.get(name, "🔧 Working")})

    def on_chat_model_start(self, serialized: dict[str, Any] | None, messages: Any, **kwargs: Any) -> None:
        self.sink({"type": "thinking", "agent": self.agent, "label": "💭 Thinking"})


def progress_callbacks(agent: str) -> list:
    sink = EVENT_SINK.get()
    return [ProgressHandler(sink, agent)] if sink else []
