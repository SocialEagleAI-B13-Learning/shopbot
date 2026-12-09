"""Step 2 checkpoint: watch the store work, without changing your real store.xlsx.

    python scripts/try_store.py

It copies data/store.xlsx to a temporary file and runs a customer journey on the copy.
"""
from __future__ import annotations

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

from app.config import settings  # noqa: E402
from app.store import Store, StoreError  # noqa: E402


def title(t: str) -> None:
    print(f"\n=== {t} " + "=" * max(0, 60 - len(t)))


def attempt(label: str, fn, *args, **kwargs):
    try:
        result = fn(*args, **kwargs)
        print(f"  OK   {label}: {result.get('message', '') if isinstance(result, dict) else result}")
        return result
    except StoreError as e:
        print(f"  NO   {label}: [{e.code}] {e.message}")
        return None


def main() -> None:
    src = settings.store_excel_path
    if not src.exists():
        print(f"{src} not found. Run first:  python scripts/seed_store.py")
        raise SystemExit(1)
    tmp = Path(tempfile.mkdtemp()) / "store_demo.xlsx"
    shutil.copy(src, tmp)
    s = Store(tmp)
    sid = "demo-session"

    title("1. Customer searches: 'black tshirt'")
    for p in s.search_products("black tshirt"):
        print(f"  {p['product_id']}  {p['name']} ({p['color']})  ₹{p['price']} (MRP ₹{p['mrp']}, "
              f"{p['discount_pct']}% off)  sizes in stock: {', '.join(p['sizes_in_stock'])}")

    title("2. Stock checks")
    for pid, size in [("TS01", "M"), ("KI01", "L"), ("TS01", "L")]:
        r = s.check_stock(pid, size)
        print(f"  {pid} size {size}: {r['message']}")

    title("3. Cart")
    attempt("Add TS01 size M", s.add_to_cart, sid, "TS01", "M", 1)
    attempt("Add TS01 size L x2", s.add_to_cart, sid, "TS01", "L", 2)
    cart = s.view_cart(sid)
    print(f"  Cart: {cart['item_count']} items, subtotal ₹{cart['subtotal']}, shipping ₹{cart['shipping_fee']}"
          f" -> total ₹{cart['total']}.  {cart['hint']}")
    attempt("Add Anarkali Kurti size M", s.add_to_cart, sid, "KI01", "M", 1)
    cart = s.view_cart(sid)
    print(f"  Cart: {cart['item_count']} items, total ₹{cart['total']} (shipping ₹{cart['shipping_fee']})")

    title("4. Checkout (safety: full card number is refused)")
    customer = {"name": "Demo User", "email": "demo@example.com", "phone": "9876501234",
                "city": "Chennai", "address": "10 Mount Road", "pincode": "600002"}
    attempt("Pay with full card number", s.place_order, sid, customer, "Card", card_last4="4111 1111 1111 1111")
    order = attempt("Pay with card last 4", s.place_order, sid, customer, "Card", card_last4="4242")

    title("5. Order queries")
    if order:
        o = s.get_order(order["order_id"], email="demo@example.com")
        print(f"  {o['order_id']}: {o['status']} - {o['eta']}")
        print("  Timeline: " + " > ".join(("[x] " if t["done"] else "[ ] ") + t["step"] for t in o["timeline"]))
    attempt("Someone else looks up SB10002", s.get_order, "SB10002", email="stranger@example.com")
    o = s.get_order("SB10002", email="priya@example.com")
    print(f"  Priya's SB10002: {o['status']} via {o['courier']} ({o['tracking_number']}) - {o['eta']}")

    title("6. Cancel / return / exchange rules")
    if order:
        attempt(f"Cancel {order['order_id']} (just placed)", s.cancel_order, order["order_id"], email="demo@example.com")
    attempt("Cancel SB10002 (already shipped)", s.cancel_order, "SB10002", email="priya@example.com")
    attempt("Return kurti from SB10001 (delivered 3 days ago)", s.request_return, "SB10001", "KI01",
            "Size too small", email="priya@example.com")
    attempt("Return jeans from SB10003 (delivered 12 days ago)", s.request_return, "SB10003", "JN01",
            "Changed mind", email="arjun@example.com")
    attempt("Return earrings from SB10006 (jewellery)", s.request_return, "SB10006", "AC03",
            "Did not like", email="ananya@example.com")
    attempt("Exchange jeans SB10013 size 28 -> 30", s.request_exchange, "SB10013", "JN04", "30",
            email="sneha@example.com")

    title("7. Support ticket")
    attempt("Create escalation ticket", s.create_ticket, sid, "Customer wants to speak to a person about SB10002",
            "Escalation", "priya@example.com", "Priya Raman", "SB10002")

    print(f"\nDone. (All changes were made on a temporary copy: {tmp})")


if __name__ == "__main__":
    main()
