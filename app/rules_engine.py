"""Business rules as small pure functions (no Excel, no LLM) - easy to test.

All numbers come from config/business_rules.yaml.
"""
from __future__ import annotations

from datetime import date, timedelta

from app.config import rules

SHIP = rules["shipping"]
FLOW: list[str] = rules["order_statuses"]["flow"]


# ---------------------------------------------------------------- delivery
def delivery_zone(city: str) -> str:
    c = (city or "").strip().lower()
    if c in {x.lower() for x in SHIP["metro_cities"]}:
        return "metro"
    if c in {x.lower() for x in SHIP["tier2_cities"]}:
        return "tier2"
    return "other"


def add_business_days(start: date, days: int) -> date:
    """Couriers deliver Monday-Saturday, so Sundays are skipped."""
    d = start
    added = 0
    while added < days:
        d += timedelta(days=1)
        if d.weekday() != 6:  # 6 = Sunday
            added += 1
    return d


def delivery_window(city: str, order_date: date, express: bool = False) -> tuple[date, date]:
    """(earliest, latest) delivery dates."""
    zone = delivery_zone(city)
    if express:
        if zone != "metro":
            raise ValueError("Express delivery is available only in metro cities")
        d = add_business_days(order_date, SHIP["express_days"])
        return d, d
    lo, hi = SHIP["delivery_days"][zone]
    return add_business_days(order_date, lo), add_business_days(order_date, hi)


# ---------------------------------------------------------------- charges
def shipping_fee(subtotal: float, express: bool = False) -> int:
    if express:
        return SHIP["express_fee"]
    return 0 if subtotal >= SHIP["free_shipping_threshold"] else SHIP["standard_fee"]


def cod_fee(payment_mode: str) -> int:
    return rules["payment"]["cod"]["fee"] if payment_mode == "COD" else 0


def order_totals(subtotal: float, payment_mode: str, express: bool = False) -> dict:
    ship = shipping_fee(subtotal, express)
    cod = cod_fee(payment_mode)
    return {"subtotal": round(subtotal, 2), "shipping_fee": ship, "cod_fee": cod,
            "total": round(subtotal + ship + cod, 2)}


def amount_for_free_shipping(subtotal: float) -> int:
    """How much more to add for free shipping (0 if already free)."""
    gap = SHIP["free_shipping_threshold"] - subtotal
    return int(gap) if gap > 0 else 0


# ---------------------------------------------------------------- status rules
def status_index(status: str) -> int:
    return FLOW.index(status) if status in FLOW else -1


def can_cancel(status: str) -> bool:
    limit = status_index(rules["cancellation"]["allowed_until_status"])
    idx = status_index(status)
    return 0 <= idx <= limit


def is_returnable_item(category: str, tags: str = "") -> bool:
    r = rules["returns"]
    if category in r["non_returnable_categories"]:
        return False
    tag_set = {t.strip() for t in (tags or "").split(",") if t.strip()}
    return not (tag_set & set(r["non_returnable_tags"]))


def return_deadline(delivered: date) -> date:
    return delivered + timedelta(days=rules["returns"]["return_window_days"])


def exchange_deadline(delivered: date) -> date:
    return delivered + timedelta(days=rules["returns"]["exchange_window_days"])


def refund_message(payment_mode: str) -> str:
    return rules["refunds"].get(payment_mode, "Refund processed to the original payment method")
