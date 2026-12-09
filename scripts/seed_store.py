"""Create data/store.xlsx with a fashion catalogue, demo customers and demo orders.

    python scripts/seed_store.py                 # dates relative to today
    python scripts/seed_store.py --date 2026-12-09
    python scripts/seed_store.py --force         # overwrite an existing store.xlsx

Demo orders are placed relative to the seed date, so there is always one order
"delivered 3 days ago" (returnable), one "delivered 12 days ago" (return window over),
one "shipped", one "placed", and so on - perfect for live demos.
"""
from __future__ import annotations

import argparse
import random
import sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import rules_engine as re_  # noqa: E402
from app.config import settings  # noqa: E402
from app.excel_db import ExcelDB  # noqa: E402
from app.schema import TABLES  # noqa: E402

APPAREL = ["S", "M", "L", "XL", "XXL"]
WAIST = ["28", "30", "32", "34", "36"]
SHOES = ["UK6", "UK7", "UK8", "UK9", "UK10"]
WOMEN_SHOES = ["UK3", "UK4", "UK5", "UK6", "UK7"]
KIDS = ["2-3Y", "4-5Y", "6-7Y", "8-9Y"]
FREE = ["Free Size"]
ONE = ["One Size"]

# product_id, name, category, gender, color, price, mrp, sizes, tags, description
CATALOG = [
    ("TS01", "Classic Crew Neck Cotton T-Shirt", "T-Shirts", "Men", "Black", 499, 799, APPAREL, "bestseller", "100% combed cotton, regular fit"),
    ("TS02", "Classic Crew Neck Cotton T-Shirt", "T-Shirts", "Men", "White", 499, 799, APPAREL, "bestseller", "100% combed cotton, regular fit"),
    ("TS03", "Graphic Print Oversized T-Shirt", "T-Shirts", "Men", "Olive", 699, 1099, APPAREL, "new", "Oversized fit with chest print"),
    ("TS04", "Polo T-Shirt Pique Cotton", "T-Shirts", "Men", "Navy Blue", 799, 1299, APPAREL, "", "Pique cotton polo with ribbed collar"),
    ("TS05", "Round Neck Slim Fit T-Shirt", "T-Shirts", "Women", "Pink", 449, 699, APPAREL, "", "Stretch cotton slim fit"),
    ("SH01", "Oxford Formal Shirt", "Shirts", "Men", "Sky Blue", 1199, 1899, APPAREL, "bestseller", "Wrinkle-free cotton Oxford weave"),
    ("SH02", "Linen Casual Shirt", "Shirts", "Men", "Beige", 1499, 2299, APPAREL, "new", "Breathable linen blend, half sleeves"),
    ("SH03", "Checked Flannel Shirt", "Shirts", "Men", "Red", 999, 1599, APPAREL, "final_sale", "Brushed flannel, final sale"),
    ("JN01", "Slim Fit Stretch Jeans", "Jeans", "Men", "Dark Blue", 1599, 2499, WAIST, "bestseller", "Mid-rise slim fit with stretch"),
    ("JN02", "Relaxed Fit Jeans", "Jeans", "Men", "Light Blue", 1399, 2199, WAIST, "", "Relaxed straight leg"),
    ("JN03", "High Rise Skinny Jeans", "Jeans", "Women", "Black", 1499, 2399, WAIST, "", "High-rise skinny fit"),
    ("JN04", "Wide Leg Jeans", "Jeans", "Women", "Mid Blue", 1699, 2599, WAIST, "new", "Trendy wide-leg silhouette"),
    ("KT01", "Cotton Straight Kurta", "Kurtas", "Men", "White", 1099, 1699, APPAREL, "festive", "Pure cotton straight kurta"),
    ("KT02", "Silk Blend Festive Kurta", "Kurtas", "Men", "Maroon", 1999, 2999, APPAREL, "festive", "Silk blend with mandarin collar"),
    ("KI01", "Anarkali Printed Kurti", "Kurtis", "Women", "Mustard Yellow", 1299, 1999, APPAREL, "festive,bestseller", "Flared Anarkali with block print"),
    ("KI02", "Straight Rayon Kurti", "Kurtis", "Women", "Teal", 799, 1299, APPAREL, "", "Rayon straight kurti, 3/4 sleeves"),
    ("KI03", "Chikankari Embroidered Kurti", "Kurtis", "Women", "White", 1799, 2799, APPAREL, "new", "Lucknowi chikankari on cotton"),
    ("ES01", "Kurta Palazzo Dupatta Set", "Ethnic Sets", "Women", "Peach", 2299, 3499, APPAREL, "festive", "3-piece printed set"),
    ("SR01", "Kanjivaram Silk Saree", "Sarees", "Women", "Red", 6999, 9999, FREE, "festive,premium", "Pure silk Kanjivaram with zari border"),
    ("SR02", "Chiffon Printed Saree", "Sarees", "Women", "Lavender", 1299, 1999, FREE, "", "Lightweight chiffon with blouse piece"),
    ("SR03", "Cotton Handloom Saree", "Sarees", "Women", "Green", 2499, 3499, FREE, "", "Handloom cotton from Chettinad"),
    ("DR01", "Floral Midi Dress", "Dresses", "Women", "Blue", 1599, 2499, APPAREL, "new", "Floral georgette midi with belt"),
    ("DR02", "Bodycon Party Dress", "Dresses", "Women", "Black", 1899, 2999, APPAREL, "", "Stretch bodycon with square neck"),
    ("TP01", "Ruffle Sleeve Top", "Tops", "Women", "White", 699, 1099, APPAREL, "", "Crepe top with ruffle sleeves"),
    ("TP02", "Crop Top Ribbed", "Tops", "Women", "Lilac", 499, 799, APPAREL, "", "Ribbed knit crop top"),
    ("JK01", "Denim Trucker Jacket", "Jackets", "Men", "Blue", 2499, 3999, APPAREL, "", "Classic denim jacket"),
    ("JK02", "Puffer Jacket", "Jackets", "Women", "Black", 2999, 4999, APPAREL, "winter", "Lightweight quilted puffer"),
    ("KD01", "Kids Cotton T-Shirt Pack of 3", "Kids Wear", "Kids", "Multicolor", 799, 1199, KIDS, "", "Pack of 3 printed tees"),
    ("KD02", "Kids Festive Kurta Pyjama", "Kids Wear", "Kids", "Yellow", 999, 1599, KIDS, "festive", "Cotton kurta with pyjama"),
    ("KD03", "Girls Party Frock", "Kids Wear", "Kids", "Pink", 1199, 1799, KIDS, "", "Tulle party frock"),
    ("FW01", "Running Shoes", "Footwear", "Men", "Grey", 2499, 3999, SHOES, "bestseller", "Cushioned running shoes"),
    ("FW02", "Leather Formal Shoes", "Footwear", "Men", "Brown", 2999, 4499, SHOES, "", "Genuine leather derby"),
    ("FW03", "Block Heel Sandals", "Footwear", "Women", "Tan", 1499, 2299, WOMEN_SHOES, "", "3-inch block heels"),
    ("FW04", "Ethnic Kolhapuri Chappals", "Footwear", "Women", "Gold", 899, 1399, WOMEN_SHOES, "festive", "Handcrafted Kolhapuri"),
    ("AC01", "Leather Sling Bag", "Accessories-Bags", "Women", "Black", 1799, 2799, ONE, "", "Vegan leather sling"),
    ("AC02", "Analog Steel Watch", "Accessories-Watches", "Men", "Silver", 2999, 4999, ONE, "", "Stainless steel, 3 ATM"),
    ("AC03", "Oxidised Jhumka Earrings", "Accessories-Jewellery", "Women", "Silver", 399, 699, ONE, "", "Oxidised silver jhumkas (non-returnable)"),
    ("IN01", "Cotton Briefs Pack of 3", "Innerwear", "Men", "Assorted", 599, 899, APPAREL, "", "Non-returnable for hygiene"),
    ("SK01", "Ankle Socks Pack of 5", "Socks", "Unisex", "Assorted", 349, 499, FREE, "", "Cotton ankle socks (non-returnable)"),
    ("SH04", "Custom Name Embroidered Shirt", "Customised", "Men", "White", 1999, 2499, APPAREL, "", "Personalised embroidery (non-returnable)"),
]

CUSTOMERS = [
    ("C001", "Priya Raman", "priya@example.com", "9840012345", "Chennai", "12, Gandhi Street, T Nagar", "600017", "ta"),
    ("C002", "Arjun Kumar", "arjun@example.com", "9876543210", "Bengaluru", "45, 5th Cross, Indiranagar", "560038", "en"),
    ("C003", "Ananya Sharma", "ananya@example.com", "9811122233", "Delhi", "B-22, Lajpat Nagar II", "110024", "hi"),
    ("C004", "Karthik Subramanian", "karthik@example.com", "9944455566", "Coimbatore", "8, Race Course Road", "641018", "ta"),
    ("C005", "Meera Iyer", "meera@example.com", "9790011223", "Madurai", "3, North Veli Street", "625001", "ta"),
    ("C006", "Rahul Verma", "rahul@example.com", "9900112233", "Lucknow", "17, Hazratganj", "226001", "hi"),
    ("C007", "Sneha Patil", "sneha@example.com", "9822334455", "Pune", "21, FC Road, Shivajinagar", "411005", "en"),
    ("C008", "Vikram Nair", "vikram@example.com", "9745566778", "Thrissur", "9, Round East", "680001", "en"),
]

COURIERS = ["Delhivery", "Blue Dart", "Ekart", "DTDC", "Xpressbees"]

# customer_idx, [(product_id, size, qty)], payment, status, days_ago_ordered, days_ago_delivered, express
DEMO_ORDERS = [
    (0, [("KI01", "M", 1), ("FW04", "UK5", 1)], "UPI", "Delivered", 8, 3, False),   # returnable
    (0, [("SR01", "Free Size", 1)], "Card", "Shipped", 2, None, False),
    (1, [("TS01", "L", 2), ("JN01", "32", 1)], "COD", "Delivered", 16, 12, False),  # return window over
    (1, [("FW01", "UK9", 1)], "Card", "Out for Delivery", 1, None, True),
    (2, [("DR01", "S", 1)], "UPI", "Placed", 0, None, False),                        # cancellable
    (2, [("AC03", "One Size", 2), ("TP01", "M", 1)], "UPI", "Delivered", 6, 2, False),  # jewellery non-returnable
    (3, [("KT02", "L", 1)], "NetBanking", "Packed", 1, None, False),                # cancellable (last chance)
    (3, [("SH03", "XL", 1)], "COD", "Delivered", 7, 4, False),                       # final sale
    (4, [("SR03", "Free Size", 1), ("ES01", "M", 1)], "COD", "Confirmed", 1, None, False),
    (5, [("JK01", "M", 1)], "Card", "Delivered", 10, 5, False),                      # return ok (day 5), exchange ok
    (5, [("IN01", "M", 2), ("SK01", "Free Size", 1)], "UPI", "Delivered", 5, 2, False),  # innerwear / socks
    (6, [("TS05", "S", 1), ("TP02", "S", 1)], "UPI", "Cancelled", 9, None, False),
    (6, [("JN04", "28", 1)], "Card", "Delivered", 12, 9, False),                     # return over, exchange ok (day 9)
    (7, [("KD01", "4-5Y", 1), ("KD03", "6-7Y", 1)], "COD", "Shipped", 3, None, False),
    (1, [("SH01", "M", 1), ("FW02", "UK8", 1)], "Card", "Delivered", 4, 1, False),
    (0, [("AC01", "One Size", 1)], "UPI", "Confirmed", 0, None, False),
]


def build_products(rng: random.Random) -> list[dict]:
    rows = []
    for pid, name, cat, gender, color, price, mrp, sizes, tags, desc in CATALOG:
        for size in sizes:
            stock = rng.choice([0, 2, 5, 8, 12, 15, 20, 25]) if len(sizes) > 1 else rng.choice([4, 6, 10])
            rows.append({"sku": f"{pid}-{size.replace(' ', '').upper()}", "product_id": pid,
                         "name": name, "category": cat, "gender": gender, "color": color,
                         "size": size, "price": price, "mrp": mrp, "stock": stock,
                         "tags": tags, "description": desc})
    # Guaranteed demo cases
    for r in rows:
        if r["sku"] == "TS01-M":
            r["stock"] = 0          # "out of stock" demo
        if r["sku"] == "KI01-L":
            r["stock"] = 1          # "only 1 left" demo
        if r["sku"] in {"TS01-L", "TS02-L", "KI01-M", "SR01-FREESIZE", "SR02-FREESIZE", "DR01-S", "FW01-UK9", "JN01-32", "JN04-30", "JK01-L"}:
            r["stock"] = max(r["stock"], 10)
    return rows


def _window_days(city: str, express: bool) -> int:
    from app.config import rules
    if express:
        return rules["shipping"]["express_days"]
    return rules["shipping"]["delivery_days"][re_.delivery_zone(city)][1]


def _sub_business_days(end: date, days: int) -> date:
    d, n = end, 0
    while n < days:
        d -= timedelta(days=1)
        if d.weekday() != 6:
            n += 1
    return d


def build_orders(seed_day: date, products: list[dict], rng: random.Random):
    by_pid_size = {(p["product_id"], p["size"]): p for p in products}
    orders, items = [], []
    for n, (ci, lines, pay, status, ago, delivered_ago, express) in enumerate(DEMO_ORDERS):
        cid, name, email, phone, city, addr, pin, _lang = CUSTOMERS[ci]
        order_id = f"SB{10001 + n}"
        if delivered_ago is not None:
            # Work backwards so the delivery lands on the last day of its promised window
            delivered_day = seed_day - timedelta(days=delivered_ago)
            order_day = _sub_business_days(delivered_day, _window_days(city, express))
        else:
            order_day = seed_day - timedelta(days=ago)
        subtotal, summary, count = 0, [], 0
        for pid, size, qty in lines:
            p = by_pid_size[(pid, size)]
            line_total = p["price"] * qty
            subtotal += line_total
            count += qty
            summary.append(f"{p['name']} ({p['color']}, {size}) x{qty}")
            items.append({"order_id": order_id, "sku": p["sku"], "product_id": pid, "name": p["name"],
                          "category": p["category"], "size": size, "color": p["color"], "qty": qty,
                          "unit_price": p["price"], "line_total": line_total,
                          "returnable": "Yes" if re_.is_returnable_item(p["category"], p["tags"]) else "No",
                          "return_status": "", "return_reason": "", "exchange_size": ""})
        totals = re_.order_totals(subtotal, pay, express)
        lo, hi = re_.delivery_window(city, order_day, express)
        shipped = status in {"Shipped", "Out for Delivery", "Delivered"}
        orders.append({
            "order_id": order_id, "customer_email": email, "customer_name": name, "phone": phone,
            "city": city, "address": addr, "pincode": pin, "zone": re_.delivery_zone(city),
            "items_summary": "; ".join(summary), "item_count": count, **totals,
            "payment_mode": pay, "card_last4": f"XXXX-{rng.randint(1000, 9999)}" if pay == "Card" else "",
            "express": "Yes" if express else "No", "status": status,
            "order_date": order_day.isoformat(),
            "expected_delivery_from": lo.isoformat(), "expected_delivery_to": hi.isoformat(),
            "shipped_date": re_.add_business_days(order_day, 1).isoformat() if shipped else "",
            "delivered_date": (seed_day - timedelta(days=delivered_ago)).isoformat() if delivered_ago is not None else "",
            "courier": rng.choice(COURIERS) if shipped else "",
            "tracking_number": f"TRK{rng.randint(10**9, 10**10 - 1)}" if shipped else "",
            "cancel_reason": "Ordered by mistake" if status == "Cancelled" else "",
            "refund_status": ("Refund completed - " + re_.refund_message(pay)) if status == "Cancelled" else "",
            "updated_at": f"{seed_day.isoformat()} 09:00",
        })
    return orders, items


def seed(path: Path, seed_day: date, force: bool = False) -> Path:
    if path.exists() and not force:
        raise FileExistsError(f"{path} already exists - use --force to overwrite")
    rng = random.Random(42)
    products = build_products(rng)
    orders, items = build_orders(seed_day, products, rng)
    customers = [{"customer_id": c[0], "name": c[1], "email": c[2], "phone": c[3], "city": c[4],
                  "address": c[5], "pincode": c[6], "preferred_language": c[7],
                  "created_at": (seed_day - timedelta(days=60)).isoformat()} for c in CUSTOMERS]
    tickets = [{"ticket_id": "TKT1001", "created_at": f"{(seed_day - timedelta(days=1)).isoformat()} 18:20",
                "session_id": "demo", "customer_email": "arjun@example.com", "customer_name": "Arjun Kumar",
                "order_id": "SB10003", "category": "Return", "priority": "Normal",
                "message": "Wants to return jeans after the return window", "status": "Resolved",
                "channel": "Email", "assigned_to": "Support Team",
                "resolution": "Explained 7-day policy, offered 10% coupon",
                "updated_at": f"{seed_day.isoformat()} 10:00"}]
    ExcelDB.create(path, TABLES, {"Products": products, "Customers": customers, "Orders": orders,
                                  "OrderItems": items, "Tickets": tickets})
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", help="seed date YYYY-MM-DD (default: today)")
    ap.add_argument("--force", action="store_true", help="overwrite existing store.xlsx")
    ap.add_argument("--path", default=str(settings.store_excel_path))
    args = ap.parse_args()
    from app.clock import today
    seed_day = date.fromisoformat(args.date) if args.date else today()
    out = seed(Path(args.path), seed_day, args.force)
    print(f"Created {out}")
    print(f"  {len(CATALOG)} products, {sum(len(c[7]) for c in CATALOG)} size variants, "
          f"{len(CUSTOMERS)} customers, {len(DEMO_ORDERS)} demo orders (SB10001-SB{10000 + len(DEMO_ORDERS)})")


if __name__ == "__main__":
    main()
