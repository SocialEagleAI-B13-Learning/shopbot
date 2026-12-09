"""Step 2: placing orders, tracking, cancel, return, exchange, tickets."""
import threading

import pytest

from app.store import Store, StoreError

S = "sess-order"
PRIYA, ARJUN = "priya@example.com", "arjun@example.com"


# ------------------------------------------------------------ place order
def test_place_order_from_cart(store, customer):
    store.add_to_cart(S, "TS01", "L", 2)
    o = store.place_order(S, customer, "UPI")
    assert o["order_id"] == "SB10017" and o["status"] == "Placed"
    assert o["total"] == 998 + 79
    assert o["expected_delivery_from"] == "2026-12-11"
    assert store.view_cart(S)["items"] == []            # cart emptied


def test_place_order_direct_items(store, customer):
    o = store.place_order(S, customer, "UPI", items=[{"product_id": "KI01", "size": "M", "qty": 1}])
    assert o["subtotal"] == 1299 and o["shipping_fee"] == 0


def test_direct_order_does_not_touch_cart(store, customer):
    store.add_to_cart(S, "TS01", "L", 1)
    store.place_order(S, customer, "UPI", items=[{"product_id": "KI01", "size": "M", "qty": 1}])
    assert store.view_cart(S)["item_count"] == 1


def test_order_reduces_stock(store, customer):
    before = store.check_stock("SR01", "Free Size")["stock"]
    store.place_order(S, customer, "UPI", items=[{"product_id": "SR01", "size": "Free Size", "qty": 2}])
    assert store.check_stock("SR01", "Free Size")["stock"] == before - 2


def test_order_ids_increment(store, customer):
    a = store.place_order(S, customer, "UPI", items=[{"product_id": "KI01", "size": "M", "qty": 1}])
    b = store.place_order(S, customer, "UPI", items=[{"product_id": "TS01", "size": "L", "qty": 1}])
    assert (a["order_id"], b["order_id"]) == ("SB10017", "SB10018")


def test_card_stored_masked(store, customer, store_path):
    o = store.place_order(S, customer, "Card", card_last4="4242",
                          items=[{"product_id": "KI01", "size": "M", "qty": 1}])
    assert o["card"] == "XXXX-4242"
    from openpyxl import load_workbook
    text = " ".join(str(c.value) for row in load_workbook(store_path)["Orders"].iter_rows() for c in row)
    assert "XXXX-4242" in text


@pytest.mark.parametrize("card", ["4111111111111111", "4111 1111 1111 1111", "5500-0000-0000-0004"])
def test_full_card_number_rejected(store, customer, card):
    with pytest.raises(StoreError) as e:
        store.place_order(S, customer, "Card", card_last4=card, items=[{"product_id": "KI01", "size": "M"}])
    assert e.value.code == "card_number_rejected"


@pytest.mark.parametrize("card", [None, "", "12", "123456"])
def test_card_last4_required(store, customer, card):
    with pytest.raises(StoreError) as e:
        store.place_order(S, customer, "Card", card_last4=card, items=[{"product_id": "KI01", "size": "M"}])
    assert e.value.code == "card_last4_required"


def test_cod_adds_fee(store, customer):
    o = store.place_order(S, customer, "COD", items=[{"product_id": "TS01", "size": "L", "qty": 1}])
    assert o["cod_fee"] == 49 and o["total"] == 499 + 79 + 49


def test_cod_limit(store, customer):
    with pytest.raises(StoreError) as e:
        store.place_order(S, customer, "COD", items=[{"product_id": "SR01", "size": "Free Size", "qty": 1}])
    assert e.value.code == "cod_limit"


def test_express_metro(store, customer):
    o = store.place_order(S, customer, "UPI", express=True, items=[{"product_id": "KI01", "size": "M"}])
    assert o["shipping_fee"] == 149 and o["expected_delivery_to"] == "2026-12-10"


def test_express_non_metro_rejected(store, customer):
    with pytest.raises(StoreError) as e:
        store.place_order(S, {**customer, "city": "Madurai"}, "UPI", express=True,
                          items=[{"product_id": "KI01", "size": "M"}])
    assert e.value.code == "express_unavailable"


@pytest.mark.parametrize("field,value,code", [
    ("email", "not-an-email", "invalid_email"), ("phone", "12345", "invalid_phone"),
    ("phone", "5876543210", "invalid_phone"), ("pincode", "60001", "invalid_pincode"),
    ("pincode", "060001", "invalid_pincode"), ("name", "", "missing_details"),
    ("address", "", "missing_details"),
])
def test_customer_validation(store, customer, field, value, code):
    with pytest.raises(StoreError) as e:
        store.place_order(S, {**customer, field: value}, "UPI", items=[{"product_id": "KI01", "size": "M"}])
    assert e.value.code == code


@pytest.mark.parametrize("phone", ["+91 98765 43210", "098765-43210", "9876543210"])
def test_phone_formats_accepted(store, customer, phone):
    o = store.place_order(S, {**customer, "phone": phone}, "UPI", items=[{"product_id": "KI01", "size": "M"}])
    assert o["ok"]


@pytest.mark.parametrize("kwargs,code", [
    ({"payment_mode": "Bitcoin"}, "invalid_payment"),
    ({"payment_mode": "UPI", "items": []}, "no_items"),
    ({"payment_mode": "UPI", "items": [{"product_id": "SK01", "size": "Free Size", "qty": 0}]}, "invalid_qty"),
    ({"payment_mode": "UPI", "items": [{"product_id": "TS01", "size": "M", "qty": 1}]}, "out_of_stock"),
    ({"payment_mode": "UPI", "items": [{"product_id": "TS01", "size": "L", "qty": 6}]}, "qty_limit"),
    ({"payment_mode": "UPI", "items": [{"product_id": "TS01", "size": "L", "qty": 5},
                                       {"product_id": "TS02", "size": "L", "qty": 5},
                                       {"product_id": "KI01", "size": "M", "qty": 1}]}, "too_many_items"),
])
def test_order_rejections(store, customer, kwargs, code):
    with pytest.raises(StoreError) as e:
        store.place_order(S, customer, **kwargs)
    assert e.value.code == code


def test_empty_cart_order(store, customer):
    with pytest.raises(StoreError) as e:
        store.place_order(S, customer, "UPI")
    assert e.value.code == "empty_cart"


def test_failed_order_changes_nothing(store, customer):
    before = store.check_stock("TS01", "L")["stock"]
    with pytest.raises(StoreError):
        store.place_order(S, customer, "UPI", items=[{"product_id": "TS01", "size": "L", "qty": 1},
                                                     {"product_id": "TS01", "size": "M", "qty": 1}])
    assert store.check_stock("TS01", "L")["stock"] == before
    assert store.list_orders(customer["email"]) == []


def test_new_customer_saved(store, customer, store_path):
    store.place_order(S, customer, "UPI", items=[{"product_id": "KI01", "size": "M"}])
    from app.excel_db import ExcelDB
    with ExcelDB(store_path).session() as s:
        assert s.first("Customers", email=customer["email"])


def test_concurrent_orders_get_unique_ids(store_path, customer):
    results, errors = [], []

    def buy():
        try:
            results.append(Store(store_path).place_order(
                "t", customer, "UPI", items=[{"product_id": "TS01", "size": "L", "qty": 1}])["order_id"])
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=buy) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors and len(set(results)) == 5


# ------------------------------------------------------------ lookup / tracking
def test_get_order_with_email(store):
    o = store.get_order("SB10002", email=PRIYA)
    assert o["status"] == "Shipped" and o["tracking_number"].startswith("TRK")


def test_get_order_with_phone(store):
    assert store.get_order("sb10002", phone="+91 98400 12345")["order_id"] == "SB10002"


@pytest.mark.parametrize("email,phone", [("arjun@example.com", None), (None, None), (None, "9999999999")])
def test_get_order_privacy(store, email, phone):
    with pytest.raises(StoreError) as e:
        store.get_order("SB10002", email=email, phone=phone)
    assert e.value.code == "verification_failed"


def test_get_order_not_found(store):
    with pytest.raises(StoreError) as e:
        store.get_order("SB99999", email=PRIYA)
    assert e.value.code == "order_not_found"


@pytest.mark.parametrize("order_id,email,eta_word", [
    ("SB10001", PRIYA, "Delivered on"), ("SB10002", PRIYA, "Arriving between"),
    ("SB10004", ARJUN, "today"), ("SB10012", "sneha@example.com", "cancelled"),
])
def test_eta_messages(store, order_id, email, eta_word):
    assert eta_word in store.get_order(order_id, email=email)["eta"]


def test_timeline(store):
    t = store.get_order("SB10002", email=PRIYA)["timeline"]
    assert [x["done"] for x in t] == [True, True, True, True, False, False]


def test_late_order_message(store, monkeypatch):
    monkeypatch.setenv("SHOPBOT_TODAY", "2026-12-20")
    assert "Running late" in store.get_order("SB10002", email=PRIYA)["eta"]


def test_list_orders_newest_first(store):
    orders = store.list_orders(PRIYA)
    assert {o["order_id"] for o in orders} == {"SB10001", "SB10002", "SB10016"}
    assert orders[0]["order_date"] >= orders[-1]["order_date"]


def test_item_return_flags(store):
    items = {i["product_id"]: i for i in store.get_order("SB10001", email=PRIYA)["items"]}
    assert items["KI01"]["can_return"] and items["KI01"]["return_until"] == "2026-12-13"


# ------------------------------------------------------------ cancel
@pytest.mark.parametrize("order_id,email", [("SB10005", "ananya@example.com"), ("SB10007", "karthik@example.com"),
                                            ("SB10009", "meera@example.com")])
def test_cancel_allowed(store, order_id, email):
    r = store.cancel_order(order_id, email=email)
    assert r["status"] == "Cancelled"
    assert store.get_order(order_id, email=email)["status"] == "Cancelled"


def test_cancel_restocks(store):
    before = store.check_stock("DR01", "S")["stock"]
    store.cancel_order("SB10005", email="ananya@example.com")
    assert store.check_stock("DR01", "S")["stock"] == before + 1


@pytest.mark.parametrize("order_id,email,word", [
    ("SB10005", "ananya@example.com", "initiated"), ("SB10009", "meera@example.com", "No payment"),
])
def test_cancel_refund_message(store, order_id, email, word):
    assert word in store.cancel_order(order_id, email=email)["refund"]


@pytest.mark.parametrize("order_id,email,code", [
    ("SB10002", PRIYA, "cannot_cancel"), ("SB10004", ARJUN, "cannot_cancel"),
    ("SB10001", PRIYA, "cannot_cancel"), ("SB10012", "sneha@example.com", "already_cancelled"),
])
def test_cancel_rejected(store, order_id, email, code):
    with pytest.raises(StoreError) as e:
        store.cancel_order(order_id, email=email)
    assert e.value.code == code


def test_cancel_needs_verification(store):
    with pytest.raises(StoreError) as e:
        store.cancel_order("SB10005", email=PRIYA)
    assert e.value.code == "verification_failed"


# ------------------------------------------------------------ returns / exchanges
def test_return_ok(store):
    r = store.request_return("SB10001", "KI01", "Too small", email=PRIYA)
    assert r["status"] == "Return Requested" and r["pickup_by"] == "2026-12-11"
    item = [i for i in store.get_order("SB10001", email=PRIYA)["items"] if i["product_id"] == "KI01"][0]
    assert item["return_status"] == "Return Requested"


@pytest.mark.parametrize("order_id,pid,email,code", [
    ("SB10003", "TS01", ARJUN, "window_closed"),
    ("SB10006", "AC03", "ananya@example.com", "not_returnable"),
    ("SB10008", "SH03", "karthik@example.com", "not_returnable"),
    ("SB10011", "IN01", "rahul@example.com", "not_returnable"),
    ("SB10011", "SK01", "rahul@example.com", "not_returnable"),
    ("SB10002", "SR01", PRIYA, "not_delivered"),
    ("SB10001", "TS01", PRIYA, "item_not_in_order"),
    ("SB10013", "JN04", "sneha@example.com", "window_closed"),
])
def test_return_rejected(store, order_id, pid, email, code):
    with pytest.raises(StoreError) as e:
        store.request_return(order_id, pid, "Did not like it", email=email)
    assert e.value.code == code


def test_return_twice_rejected(store):
    store.request_return("SB10001", "KI01", "Too small", email=PRIYA)
    with pytest.raises(StoreError):
        store.request_return("SB10001", "KI01", "Too small", email=PRIYA)


def test_return_reason_required(store):
    with pytest.raises(StoreError) as e:
        store.request_return("SB10001", "KI01", "  ", email=PRIYA)
    assert e.value.code == "reason_required"


def test_return_on_last_day(store, monkeypatch):
    monkeypatch.setenv("SHOPBOT_TODAY", "2026-12-13")      # delivered 6 Dec + 7 days
    assert store.request_return("SB10001", "KI01", "Too small", email=PRIYA)["ok"]


def test_return_day_after_deadline(store, monkeypatch):
    monkeypatch.setenv("SHOPBOT_TODAY", "2026-12-14")
    with pytest.raises(StoreError) as e:
        store.request_return("SB10001", "KI01", "Too small", email=PRIYA)
    assert e.value.code == "window_closed"


def test_exchange_within_exchange_window(store):
    r = store.request_exchange("SB10013", "JN04", "30", email="sneha@example.com")
    assert (r["from_size"], r["to_size"]) == ("28", "30")


@pytest.mark.parametrize("new_size,code", [("28", "same_size"), ("40", "invalid_size")])
def test_exchange_rejected(store, new_size, code):
    with pytest.raises(StoreError) as e:
        store.request_exchange("SB10013", "JN04", new_size, email="sneha@example.com")
    assert e.value.code == code


def test_exchange_reserves_stock(store):
    before = store.check_stock("JK01", "L")["stock"]
    if before == 0:
        pytest.skip("seed has no stock for JK01-L")
    store.request_exchange("SB10010", "JK01", "L", email="rahul@example.com")
    assert store.check_stock("JK01", "L")["stock"] == before - 1


# ------------------------------------------------------------ tickets
def test_create_ticket(store):
    t = store.create_ticket(S, "Wants to talk to a human", "Escalation", "x@example.com", order_id="SB10002")
    assert t["ticket_id"] == "TKT1002" and t["status"] == "Open"


def test_ticket_ids_increment(store):
    a = store.create_ticket(S, "one")["ticket_id"]
    b = store.create_ticket(S, "two")["ticket_id"]
    assert int(b[3:]) == int(a[3:]) + 1


def test_ticket_message_required(store):
    with pytest.raises(StoreError):
        store.create_ticket(S, "")


def test_update_ticket(store):
    tid = store.create_ticket(S, "help")["ticket_id"]
    t = store.update_ticket(tid, status="In Progress", assigned_to="Senthil")
    assert t["status"] == "In Progress" and t["assigned_to"] == "Senthil"


def test_update_ticket_invalid_status(store):
    tid = store.create_ticket(S, "help")["ticket_id"]
    with pytest.raises(StoreError):
        store.update_ticket(tid, status="Done-ish")


def test_list_open_tickets(store):
    store.create_ticket(S, "help")
    assert all(t["status"] == "Open" for t in store.list_tickets("Open"))


def test_ticket_not_found(store):
    with pytest.raises(StoreError) as e:
        store.get_ticket("TKT0000")
    assert e.value.code == "ticket_not_found"


def test_store_error_to_dict():
    d = StoreError("x", "msg").to_dict()
    assert d == {"ok": False, "error": "x", "message": "msg"}
