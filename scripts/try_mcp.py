"""Step 3 checkpoint: start the MCP server like an agent would, list its tools, call a few.

    python scripts/try_mcp.py

Runs on a temporary copy of data/store.xlsx, so your real store is not changed.
"""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # noqa: BLE001
    pass

from mcp import ClientSession, StdioServerParameters  # noqa: E402
from mcp.client.stdio import stdio_client  # noqa: E402

from app.config import settings  # noqa: E402


async def main() -> None:
    if not settings.store_excel_path.exists():
        print("store.xlsx not found. Run first:  python scripts/seed_store.py")
        raise SystemExit(1)
    tmp = Path(tempfile.mkdtemp()) / "store_mcp_demo.xlsx"
    shutil.copy(settings.store_excel_path, tmp)

    params = StdioServerParameters(command=sys.executable, args=["-m", "mcp_server.server"], cwd=str(ROOT),
                                   env={**os.environ, "STORE_EXCEL_PATH": str(tmp), "PYTHONPATH": str(ROOT)})
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            init = await session.initialize()
            print(f"Connected to MCP server '{init.serverInfo.name}'\n")

            tools = (await session.list_tools()).tools
            print(f"{len(tools)} tools available:")
            for t in tools:
                kind = ("read-only" if t.annotations.readOnlyHint else
                        "DESTRUCTIVE" if t.annotations.destructiveHint else "writes")
                print(f"  - {t.name:<22} [{kind:<11}] {t.description.splitlines()[0][:70]}")

            async def show(name: str, args: dict) -> dict:
                r = await session.call_tool(name, args)
                data = r.structuredContent or json.loads(r.content[0].text)
                status = "OK " if data.get("ok") else "NO "
                msg = (data.get("message")
                       or (f"{data['order_id']}: {data['status']} - {data['eta']}" if "eta" in data else "")
                       or (f"{data.get('count')} result(s)" if "count" in data else ""))
                print(f"\n> {name}({json.dumps(args, ensure_ascii=False)[:90]})\n  {status} {msg}")
                return data

            r = await show("search_products", {"query": "kurti", "max_price": 1500})
            for p in r.get("results", []):
                print(f"     {p['product_id']} {p['name']} ₹{p['price']} sizes {p['sizes_in_stock']}")
            await show("get_delivery_estimate", {"city": "Madurai"})
            await show("add_to_cart", {"session_id": "mcp-demo", "product_id": "KI02", "size": "M", "qty": 1})
            await show("place_order", {"session_id": "mcp-demo", "name": "Demo User", "email": "demo@example.com",
                                       "phone": "9876501234", "city": "Madurai", "address": "4 Town Hall Road",
                                       "pincode": "625001", "payment_mode": "COD"})
            await show("get_order_status", {"order_id": "SB10002", "email": "stranger@example.com"})
            await show("get_order_status", {"order_id": "SB10002", "email": "priya@example.com"})
            await show("request_return", {"order_id": "SB10006", "product_id": "AC03", "reason": "Not needed",
                                          "email": "ananya@example.com"})

    print(f"\nDone. Changes were made on a temporary copy: {tmp}")


if __name__ == "__main__":
    asyncio.run(main())
