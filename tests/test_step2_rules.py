"""Step 2: business-rule functions (pure, no Excel)."""
from datetime import date

import pytest

from app import rules_engine as R


@pytest.mark.parametrize("city,zone", [
    ("Chennai", "metro"), ("chennai", "metro"), ("  Mumbai ", "metro"), ("Bengaluru", "metro"),
    ("Delhi", "metro"), ("Hyderabad", "metro"), ("Coimbatore", "tier2"), ("Madurai", "tier2"),
    ("Kochi", "tier2"), ("Jaipur", "tier2"), ("Thrissur", "other"), ("Ooty", "other"), ("", "other"),
])
def test_delivery_zone(city, zone):
    assert R.delivery_zone(city) == zone


@pytest.mark.parametrize("start,days,expected", [
    ("2026-12-09", 1, "2026-12-10"),   # Wed -> Thu
    ("2026-12-12", 1, "2026-12-14"),   # Sat -> Mon (skip Sunday)
    ("2026-12-09", 3, "2026-12-12"),   # Wed -> Sat
    ("2026-12-09", 4, "2026-12-14"),   # skips Sunday 13th
    ("2026-12-13", 1, "2026-12-14"),   # Sun -> Mon
])
def test_add_business_days(start, days, expected):
    assert R.add_business_days(date.fromisoformat(start), days) == date.fromisoformat(expected)


@pytest.mark.parametrize("city,lo,hi", [
    ("Chennai", "2026-12-11", "2026-12-12"),
    ("Madurai", "2026-12-14", "2026-12-15"),
    ("Thrissur", "2026-12-15", "2026-12-17"),
])
def test_delivery_window(city, lo, hi):
    assert R.delivery_window(city, date(2026, 12, 9)) == (date.fromisoformat(lo), date.fromisoformat(hi))


def test_express_metro_next_day():
    assert R.delivery_window("Pune", date(2026, 12, 9), express=True) == (date(2026, 12, 10),) * 2


@pytest.mark.parametrize("city", ["Madurai", "Thrissur"])
def test_express_not_outside_metro(city):
    with pytest.raises(ValueError):
        R.delivery_window(city, date(2026, 12, 9), express=True)


@pytest.mark.parametrize("subtotal,express,fee", [
    (499, False, 79), (998, False, 79), (999, False, 0), (5000, False, 0), (499, True, 149), (2000, True, 149),
])
def test_shipping_fee(subtotal, express, fee):
    assert R.shipping_fee(subtotal, express) == fee


@pytest.mark.parametrize("mode,fee", [("COD", 49), ("UPI", 0), ("Card", 0), ("NetBanking", 0)])
def test_cod_fee(mode, fee):
    assert R.cod_fee(mode) == fee


def test_order_totals_cod_small_order():
    assert R.order_totals(499, "COD") == {"subtotal": 499, "shipping_fee": 79, "cod_fee": 49, "total": 627}


@pytest.mark.parametrize("subtotal,gap", [(500, 499), (999, 0), (1500, 0), (0, 999)])
def test_free_shipping_gap(subtotal, gap):
    assert R.amount_for_free_shipping(subtotal) == gap


@pytest.mark.parametrize("status,ok", [
    ("Placed", True), ("Confirmed", True), ("Packed", True), ("Shipped", False),
    ("Out for Delivery", False), ("Delivered", False), ("Cancelled", False), ("Return Requested", False),
])
def test_can_cancel(status, ok):
    assert R.can_cancel(status) is ok


@pytest.mark.parametrize("category,tags,ok", [
    ("T-Shirts", "", True), ("Sarees", "festive", True), ("Innerwear", "", False), ("Socks", "", False),
    ("Accessories-Jewellery", "", False), ("Customised", "", False), ("Shirts", "final_sale", False),
    ("Shirts", "new, final_sale", False), ("Accessories-Bags", "", True),
])
def test_is_returnable_item(category, tags, ok):
    assert R.is_returnable_item(category, tags) is ok


def test_return_and_exchange_deadlines():
    d = date(2026, 12, 1)
    assert R.return_deadline(d) == date(2026, 12, 8)
    assert R.exchange_deadline(d) == date(2026, 12, 11)


@pytest.mark.parametrize("mode,word", [("UPI", "UPI"), ("Card", "card"), ("COD", "48 hours"), ("Wallet", "original")])
def test_refund_message(mode, word):
    assert word in R.refund_message(mode)
