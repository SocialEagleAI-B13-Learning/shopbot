"""Order agent - shops, places and manages orders through MCP tools.

Built on agents/base.py. Placing or cancelling an order PAUSES the graph until the customer confirms
(enforced in code, not just asked for in the prompt).
"""
from __future__ import annotations

from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool

from agents.base import (MAX_HISTORY, RECURSION_LIMIT, AgentReply, BaseAgent, build_agent_graph,  # noqa: F401
                         parse_yes_no, trim_history)
from agents.mcp_bridge import MCPToolbox
from agents.prompts import order_agent_prompt

ORDER_TOOLS = [
    "search_products", "get_product_details", "check_stock", "add_to_cart", "view_cart",
    "update_cart_item", "remove_from_cart", "clear_cart", "get_delivery_estimate", "place_order",
    "get_order_status", "list_my_orders", "cancel_order", "request_return", "request_exchange",
    "get_store_policies", "create_support_ticket",
    "complete_the_look", "customers_also_bought", "shop_by_occasion", "recommend_for_me",
]
CONFIRM_TOOLS = {"place_order", "cancel_order"}


def _money(x: Any) -> str:
    try:
        return f"₹{float(x):,.0f}"
    except (TypeError, ValueError):
        return str(x)


async def build_confirmation(toolbox: MCPToolbox, calls: list[dict], session_id: str) -> dict:
    """Human-readable summary of what the agent wants to do."""
    actions = []
    for tc in calls:
        args = {k: v for k, v in tc["args"].items() if k != "session_id"}
        if tc["name"] == "place_order":
            lines, total = [], None
            if args.get("items"):
                subtotal = 0
                for it in args["items"]:
                    p = await toolbox.call("get_product_details", {"product_id": it["product_id"]})
                    name = p.get("name", it["product_id"])
                    price = p.get("price", 0) or 0
                    qty = int(it.get("qty", 1))
                    subtotal += price * qty
                    lines.append(f"{qty} x {name} ({it['size']}) - {_money(price * qty)}")
                total_hint = f"Subtotal {_money(subtotal)} + shipping/COD fee if any"
            else:
                cart = await toolbox.call("view_cart", {"payment_mode": args.get("payment_mode", "UPI"),
                                                        "express": bool(args.get("express"))}, session_id)
                for it in cart.get("items", []):
                    lines.append(f"{it['qty']} x {it['name']} ({it['color']}, {it['size']}) - {_money(it['line_total'])}")
                total = cart.get("total")
                total_hint = (f"Total {_money(total)} (shipping {_money(cart.get('shipping_fee', 0))}"
                              + (f", COD fee {_money(cart.get('cod_fee'))}" if cart.get("cod_fee") else "") + ")")
            pay = args.get("payment_mode", "")
            if pay == "Card" and args.get("card_last4"):
                pay += f" (card ending {str(args['card_last4'])[-4:]})"
            actions.append({
                "tool": "place_order", "title": "Place this order?", "items": lines, "total": total,
                "details": [total_hint, f"Deliver to: {args.get('name', '')}, {args.get('address', '')}, "
                                        f"{args.get('city', '')} - {args.get('pincode', '')}",
                            f"Payment: {pay}" + (" | Express delivery" if args.get("express") else "")],
            })
        elif tc["name"] == "cancel_order":
            actions.append({"tool": "cancel_order", "title": f"Cancel order {args.get('order_id', '')}?",
                            "items": [], "total": None,
                            "details": [f"Reason: {args.get('reason', 'Not given')}"]})
    summary = "\n\n".join(
        a["title"] + ("\n" + "\n".join(f"  • {l}" for l in a["items"]) if a["items"] else "")
        + "\n" + "\n".join(f"  {d}" for d in a["details"]) for a in actions)
    return {"type": "confirm", "actions": actions, "summary": summary}


def build_order_graph(llm: BaseChatModel, tools: list[BaseTool], toolbox: MCPToolbox,
                      checkpointer: Any | None = None, confirm_tools: set[str] = CONFIRM_TOOLS):
    return build_agent_graph(llm, tools, toolbox, order_agent_prompt, confirm_tools, build_confirmation,
                             checkpointer)


class OrderAgent(BaseAgent):
    AGENT_NAME = "order-agent"
    RUN_NAME = "ShopBot Order Agent"
    TOOLS = ORDER_TOOLS
    CONFIRM_TOOLS = CONFIRM_TOOLS

    def system_prompt(self) -> str:
        return order_agent_prompt()

    async def build_confirmation(self, toolbox: MCPToolbox, calls: list[dict], session_id: str) -> dict:
        return await build_confirmation(toolbox, calls, session_id)
