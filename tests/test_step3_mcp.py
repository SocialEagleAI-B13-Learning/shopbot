"""Step 3: the MCP server - tool contracts, results, errors, transports."""
import json
import sys
from pathlib import Path

import pytest
from mcp.shared.memory import create_connected_server_and_client_session

import mcp_server.server as srv

ROOT = Path(__file__).resolve().parent.parent
PRIYA = "priya@example.com"

EXPECTED_TOOLS = {
    "search_products", "get_product_details", "check_stock", "add_to_cart", "view_cart",
    "update_cart_item", "remove_from_cart", "clear_cart", "get_delivery_estimate", "place_order",
    "get_order_status", "list_my_orders", "cancel_order", "request_return", "request_exchange",
    "get_store_policies", "create_support_ticket", "get_ticket_status",
    "complete_the_look", "customers_also_bought", "shop_by_occasion", "recommend_for_me", "search_faq",
}
READ_ONLY = {"search_products", "get_product_details", "check_stock", "view_cart", "get_delivery_estimate",
             "get_order_status", "list_my_orders", "get_store_policies", "get_ticket_status",
             "complete_the_look", "customers_also_bought", "shop_by_occasion", "recommend_for_me",
             "search_faq"}
DESTRUCTIVE = {"cancel_order", "clear_cart"}
CUSTOMER = {"name": "Mcp Tester", "email": "mcp@example.com", "phone": "9876511111", "city": "Chennai",
            "address": "5 Beach Road", "pincode": "600004"}


@pytest.fixture
def mcp_env(store_path, monkeypatch):
    monkeypatch.setenv("STORE_EXCEL_PATH", str(store_path))
    return store_path


async def call(name, args=None):
    async with create_connected_server_and_client_session(srv.mcp._mcp_server) as c:
        r = await c.call_tool(name, args or {})
        return r


async def ok(name, args=None):
    r = await call(name, args)
    assert not r.isError, r.content[0].text
    return r.structuredContent


# ------------------------------------------------------------------ contract
async def list_tools():
    async with create_connected_server_and_client_session(srv.mcp._mcp_server) as c:
        return {t.name: t for t in (await c.list_tools()).tools}


async def test_exact_tool_set():
    assert set(await list_tools()) == EXPECTED_TOOLS


@pytest.mark.parametrize("name", sorted(EXPECTED_TOOLS))
async def test_tool_has_description(name):
    tool = (await list_tools())[name]
    assert tool.description and len(tool.description) > 20


@pytest.mark.parametrize("name", sorted(EXPECTED_TOOLS))
async def test_tool_annotations(name):
    a = (await list_tools())[name].annotations
    assert a.readOnlyHint is (name in READ_ONLY)
    assert a.destructiveHint is (name in DESTRUCTIVE)


@pytest.mark.parametrize("name", sorted(EXPECTED_TOOLS))
async def test_no_tool_accepts_full_card_or_cvv(name):
    props = json.dumps((await list_tools())[name].inputSchema).lower()
    assert "card_number" not in props and "cvv" not in props


async def test_place_order_schema():
    schema = (await list_tools())["place_order"].inputSchema
    assert schema["properties"]["payment_mode"]["enum"] == ["UPI", "Card", "NetBanking", "COD"]
    line = schema["$defs"]["OrderLine"]["properties"]["qty"]
    assert (line["minimum"], line["maximum"]) == (1, 5)
    assert {"session_id", "name", "email", "phone", "city", "address", "pincode", "payment_mode"} <= set(schema["required"])


async def test_server_instructions_mention_card_safety():
    assert "last 4 digits" in srv.INSTRUCTIONS


# ------------------------------------------------------------------ catalogue
@pytest.mark.parametrize("args,first", [
    ({"query": "kanjivaram saree"}, "SR01"), ({"query": "black tshirt"}, "TS01"),
    ({"category": "Sarees", "max_price": 3000}, "SR02"), ({"query": "jhumka"}, "AC03"),
])
async def test_search(mcp_env, args, first):
    r = await ok("search_products", args)
    assert r["ok"] and r["results"][0]["product_id"] == first


async def test_search_limit_capped(mcp_env):
    assert (await ok("search_products", {"limit": 50}))["count"] == 10


async def test_search_no_results(mcp_env):
    r = await ok("search_products", {"query": "laptop"})
    assert r["ok"] and r["count"] == 0


async def test_product_details(mcp_env):
    r = await ok("get_product_details", {"product_id": "KI01"})
    assert r["name"] == "Anarkali Printed Kurti" and "M" in r["sizes_in_stock"]


@pytest.mark.parametrize("pid,size,available", [("TS01", "M", False), ("KI01", "L", True)])
async def test_check_stock(mcp_env, pid, size, available):
    assert (await ok("check_stock", {"product_id": pid, "size": size}))["available"] is available


# ------------------------------------------------------------------ cart
async def test_cart_flow(mcp_env):
    r = await ok("add_to_cart", {"session_id": "m1", "product_id": "TS01", "size": "L", "qty": 2})
    assert r["item_count"] == 2
    r = await ok("update_cart_item", {"session_id": "m1", "product_id": "TS01", "size": "L", "qty": 3})
    assert r["items"][0]["qty"] == 3
    r = await ok("view_cart", {"session_id": "m1", "payment_mode": "COD"})
    assert r["cod_fee"] == 49
    r = await ok("remove_from_cart", {"session_id": "m1", "product_id": "TS01", "size": "L"})
    assert r["items"] == []


async def test_clear_cart(mcp_env):
    await ok("add_to_cart", {"session_id": "m2", "product_id": "KI01", "size": "M"})
    assert (await ok("clear_cart", {"session_id": "m2"}))["item_count"] == 0


# ------------------------------------------------------------------ orders
@pytest.mark.parametrize("city,express,zone", [("Chennai", False, "metro"), ("Madurai", False, "tier2"),
                                               ("Ooty", False, "other"), ("Pune", True, "metro")])
async def test_delivery_estimate(mcp_env, city, express, zone):
    r = await ok("get_delivery_estimate", {"city": city, "express": express})
    assert r["zone"] == zone and r["earliest"] <= r["latest"]


async def test_delivery_estimate_express_non_metro(mcp_env):
    r = await ok("get_delivery_estimate", {"city": "Madurai", "express": True})
    assert r["ok"] is False and r["error"] == "express_unavailable"


async def test_place_order_direct(mcp_env):
    r = await ok("place_order", {"session_id": "m3", **CUSTOMER, "payment_mode": "UPI",
                                 "items": [{"product_id": "KI01", "size": "M", "qty": 1}]})
    assert r["ok"] and r["order_id"] == "SB10017"


async def test_place_order_from_cart(mcp_env):
    await ok("add_to_cart", {"session_id": "m4", "product_id": "SR02", "size": "Free Size"})
    r = await ok("place_order", {"session_id": "m4", **CUSTOMER, "payment_mode": "Card", "card_last4": "1234"})
    assert r["card"] == "XXXX-1234"


async def test_full_journey(mcp_env):
    sid = "journey"
    found = await ok("search_products", {"query": "running shoes"})
    pid = found["results"][0]["product_id"]
    await ok("add_to_cart", {"session_id": sid, "product_id": pid, "size": "UK9"})
    order = await ok("place_order", {"session_id": sid, **CUSTOMER, "payment_mode": "UPI"})
    status = await ok("get_order_status", {"order_id": order["order_id"], "email": CUSTOMER["email"]})
    assert status["status"] == "Placed" and status["can_cancel"]
    mine = await ok("list_my_orders", {"email": CUSTOMER["email"]})
    assert mine["count"] == 1
    cancelled = await ok("cancel_order", {"order_id": order["order_id"], "email": CUSTOMER["email"]})
    assert cancelled["status"] == "Cancelled"


async def test_order_status_by_phone(mcp_env):
    r = await ok("get_order_status", {"order_id": "SB10002", "phone": "9840012345"})
    assert r["status"] == "Shipped"


async def test_return_and_exchange(mcp_env):
    r = await ok("request_return", {"order_id": "SB10001", "product_id": "KI01", "reason": "Too small", "email": PRIYA})
    assert r["status"] == "Return Requested"
    r = await ok("request_exchange", {"order_id": "SB10013", "product_id": "JN04", "new_size": "30",
                                      "email": "sneha@example.com"})
    assert r["to_size"] == "30"


# ------------------------------------------------------------------ business errors come back as data
@pytest.mark.parametrize("tool,args,code", [
    ("check_stock", {"product_id": "ZZ99", "size": "M"}, "product_not_found"),
    ("check_stock", {"product_id": "JN01", "size": "XL"}, "invalid_size"),
    ("add_to_cart", {"session_id": "e", "product_id": "TS01", "size": "M"}, "out_of_stock"),
    ("add_to_cart", {"session_id": "e", "product_id": "TS01", "size": "L", "qty": 6}, "qty_limit"),
    ("remove_from_cart", {"session_id": "e", "product_id": "TS01", "size": "L"}, "not_in_cart"),
    ("place_order", {"session_id": "e", **CUSTOMER, "payment_mode": "UPI"}, "empty_cart"),
    ("place_order", {"session_id": "e", **CUSTOMER, "payment_mode": "Card", "card_last4": "4111111111111111",
                     "items": [{"product_id": "KI01", "size": "M"}]}, "card_number_rejected"),
    ("place_order", {"session_id": "e", **CUSTOMER, "payment_mode": "COD",
                     "items": [{"product_id": "SR01", "size": "Free Size"}]}, "cod_limit"),
    ("place_order", {"session_id": "e", **{**CUSTOMER, "phone": "123"}, "payment_mode": "UPI",
                     "items": [{"product_id": "KI01", "size": "M"}]}, "invalid_phone"),
    ("get_order_status", {"order_id": "SB10002", "email": "stranger@example.com"}, "verification_failed"),
    ("get_order_status", {"order_id": "SB99999", "email": PRIYA}, "order_not_found"),
    ("cancel_order", {"order_id": "SB10002", "email": PRIYA}, "cannot_cancel"),
    ("request_return", {"order_id": "SB10003", "product_id": "TS01", "reason": "x", "email": "arjun@example.com"}, "window_closed"),
    ("request_return", {"order_id": "SB10006", "product_id": "AC03", "reason": "x", "email": "ananya@example.com"}, "not_returnable"),
    ("request_exchange", {"order_id": "SB10013", "product_id": "JN04", "new_size": "28", "email": "sneha@example.com"}, "same_size"),
    ("get_ticket_status", {"ticket_id": "TKT0000"}, "ticket_not_found"),
    ("create_support_ticket", {"session_id": "e", "message": ""}, "message_required"),
])
async def test_business_errors(mcp_env, tool, args, code):
    r = await call(tool, args)
    assert not r.isError                         # the agent gets a normal result...
    assert r.structuredContent["ok"] is False    # ...that says what went wrong
    assert r.structuredContent["error"] == code
    assert r.structuredContent["message"]


# ------------------------------------------------------------------ bad arguments are rejected by the schema
@pytest.mark.parametrize("tool,args", [
    ("place_order", {"session_id": "s", "payment_mode": "Bitcoin"}),
    ("place_order", {"session_id": "s", **CUSTOMER, "payment_mode": "UPI",
                     "items": [{"product_id": "KI01", "size": "M", "qty": 9}]}),
    ("view_cart", {"session_id": "s", "payment_mode": "Crypto"}),
    ("check_stock", {"product_id": "TS01"}),
    ("create_support_ticket", {"session_id": "s", "message": "x", "priority": "Panic"}),
    ("get_store_policies", {"topic": "secrets"}),
])
async def test_schema_validation(mcp_env, tool, args):
    assert (await call(tool, args)).isError


# ------------------------------------------------------------------ policies, tickets, resource
@pytest.mark.parametrize("topic", ["shipping", "returns", "payment", "cancellation", "refunds", "support"])
async def test_policies_by_topic(mcp_env, topic):
    r = await ok("get_store_policies", {"topic": topic})
    assert list(r["policies"]) == [topic]


async def test_policies_numbers_match_config(mcp_env):
    r = await ok("get_store_policies", {"topic": "all"})
    assert r["policies"]["returns"]["return_window_days"] == 7
    assert r["policies"]["payment"]["cod"]["max_order_value"] == 5000


async def test_ticket_create_and_status(mcp_env):
    t = await ok("create_support_ticket", {"session_id": "t", "message": "Damaged saree", "category": "Damage",
                                           "email": PRIYA, "order_id": "SB10001", "priority": "High"})
    s = await ok("get_ticket_status", {"ticket_id": t["ticket_id"]})
    assert s["status"] == "Open" and s["priority"] == "High"


async def test_policies_resource(mcp_env):
    async with create_connected_server_and_client_session(srv.mcp._mcp_server) as c:
        res = await c.read_resource("shopbot://policies")
    assert json.loads(res.contents[0].text)["policies"]["shipping"]["standard_fee"] == 79


# ------------------------------------------------------------------ infrastructure errors
async def test_store_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("STORE_EXCEL_PATH", str(tmp_path / "missing.xlsx"))
    r = await call("check_stock", {"product_id": "TS01", "size": "L"})
    assert r.structuredContent["error"] == "store_missing"


async def test_store_busy(mcp_env, monkeypatch):
    from app.excel_db import StoreBusyError

    def busy(*_a, **_k):
        raise StoreBusyError("Cannot save store.xlsx - close it in Excel and try again")

    monkeypatch.setattr(srv.Store, "add_to_cart", busy)
    r = await call("add_to_cart", {"session_id": "b", "product_id": "TS01", "size": "L"})
    assert r.structuredContent["error"] == "store_busy" and "Excel" in r.structuredContent["message"]


def test_store_switches_with_env(store_path, monkeypatch, tmp_path):
    monkeypatch.setenv("STORE_EXCEL_PATH", str(store_path))
    a = srv.get_store()
    monkeypatch.setenv("STORE_EXCEL_PATH", str(tmp_path / "other.xlsx"))
    assert srv.get_store() is not a


# ------------------------------------------------------------------ real subprocess over stdio (what agents use)
async def test_stdio_subprocess_with_langchain_adapter(mcp_env):
    from langchain_mcp_adapters.client import MultiServerMCPClient
    client = MultiServerMCPClient({"shopbot": {
        "transport": "stdio", "command": sys.executable, "args": ["-m", "mcp_server.server"],
        "cwd": str(ROOT), "env": {"STORE_EXCEL_PATH": str(mcp_env), "SHOPBOT_TODAY": "2026-12-09",
                                  "PYTHONPATH": str(ROOT)}}})
    tools = {t.name: t for t in await client.get_tools()}
    assert set(tools) == EXPECTED_TOOLS
    out = await tools["get_delivery_estimate"].ainvoke({"city": "Madurai"})
    text = out[0]["text"] if isinstance(out, list) else str(out)
    assert json.loads(text)["latest"] == "2026-12-15"
