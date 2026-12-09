"""Step 2: cart operations."""
import pytest

from app.store import StoreError

S = "sess-cart"


def test_empty_cart(store):
    c = store.view_cart(S)
    assert c["items"] == [] and c["total"] == 0 and c["hint"] == ""


def test_add_and_view(store):
    c = store.add_to_cart(S, "TS01", "L", 2)
    assert c["item_count"] == 2 and c["subtotal"] == 998
    assert c["shipping_fee"] == 79 and c["free_shipping_gap"] == 1
    assert "Add" in c["hint"] and "Added 2" in c["message"]


def test_add_same_item_merges(store):
    store.add_to_cart(S, "TS01", "L", 1)
    c = store.add_to_cart(S, "TS01", "L", 2)
    assert len(c["items"]) == 1 and c["items"][0]["qty"] == 3


def test_free_shipping_reached(store):
    store.add_to_cart(S, "TS01", "L", 1)
    c = store.add_to_cart(S, "JN01", "32", 1)
    assert c["shipping_fee"] == 0 and c["hint"] == ""


def test_carts_are_separate_per_session(store):
    store.add_to_cart("a", "TS01", "L", 1)
    assert store.view_cart("b")["items"] == []


def test_cod_fee_shown_in_cart(store):
    store.add_to_cart(S, "SR02", "Free Size", 1)
    assert store.view_cart(S, payment_mode="COD")["cod_fee"] == 49


@pytest.mark.parametrize("pid,size,qty,code", [
    ("TS01", "M", 1, "out_of_stock"),
    ("KI01", "L", 2, "insufficient_stock"),
    ("TS01", "L", 6, "qty_limit"),
    ("TS01", "L", 0, "invalid_qty"),
    ("TS01", "XXXL", 1, "invalid_size"),
    ("NOPE", "M", 1, "product_not_found"),
])
def test_add_rejections(store, pid, size, qty, code):
    with pytest.raises(StoreError) as e:
        store.add_to_cart(S, pid, size, qty)
    assert e.value.code == code


def test_merge_respects_qty_limit(store):
    store.add_to_cart(S, "TS01", "L", 4)
    with pytest.raises(StoreError) as e:
        store.add_to_cart(S, "TS01", "L", 2)
    assert e.value.code == "qty_limit"


def test_cart_item_limit(store):
    store.add_to_cart(S, "TS01", "L", 5)
    store.add_to_cart(S, "TS02", "L", 5)
    with pytest.raises(StoreError) as e:
        store.add_to_cart(S, "KI01", "M", 1)
    assert e.value.code == "cart_full"


def test_update_qty(store):
    store.add_to_cart(S, "TS01", "L", 1)
    assert store.update_cart_qty(S, "TS01", "L", 3)["items"][0]["qty"] == 3


def test_update_qty_zero_removes(store):
    store.add_to_cart(S, "TS01", "L", 1)
    assert store.update_cart_qty(S, "TS01", "L", 0)["items"] == []


def test_remove_not_in_cart(store):
    with pytest.raises(StoreError) as e:
        store.remove_from_cart(S, "TS01", "L")
    assert e.value.code == "not_in_cart"


def test_remove_one_of_two(store):
    store.add_to_cart(S, "TS01", "L", 1)
    store.add_to_cart(S, "KI01", "M", 1)
    c = store.remove_from_cart(S, "TS01", "L")
    assert [i["product_id"] for i in c["items"]] == ["KI01"]


def test_clear_cart(store):
    store.add_to_cart(S, "TS01", "L", 1)
    store.add_to_cart(S, "KI01", "M", 1)
    assert store.clear_cart(S)["items"] == []


def test_cart_persists_in_excel(store, store_path):
    from app.store import Store
    store.add_to_cart(S, "TS01", "L", 2)
    assert Store(store_path).view_cart(S)["item_count"] == 2
