"""Step 2: catalogue, search and stock."""
import pytest

from app.store import StoreError


def ids(results):
    return [p["product_id"] for p in results]


def test_catalogue_has_40_products(store):
    assert len(store.search_products(in_stock_only=False, limit=100)) == 40


@pytest.mark.parametrize("query,expected_first", [
    ("black tshirt", "TS01"), ("black t-shirt for men", "TS01"), ("kanjivaram saree", "SR01"),
    ("silk sari", "SR01"), ("running shoes", "FW01"), ("runing shoes", "FW01"), ("jhumka", "AC03"),
    ("earrings", "AC03"), ("denim jacket", "JK01"), ("frock", "KD03"), ("party dress", "DR02"),
    ("chikankari", "KI03"), ("leather sling bag", "AC01"), ("steel watch", "AC02"), ("kolhapuri", "FW04"),
])
def test_search_finds_product(store, query, expected_first):
    assert ids(store.search_products(query))[0] == expected_first


@pytest.mark.parametrize("query,must_include,must_exclude", [
    ("kurti", {"KI01", "KI02", "KI03"}, {"KT01", "KT02"}),
    ("jeans for women", {"JN03", "JN04"}, {"JN01", "JN02"}),
    ("womens jeans", {"JN03", "JN04"}, {"JN01", "JN02"}),
    ("red", {"SR01", "SH03"}, {"KI03"}),
    ("tees", {"TS01", "TS02", "TS05"}, {"AC02"}),
    ("white kurta", {"KT01"}, {"KT02"}),
    ("sareee", {"SR01", "SR02", "SR03"}, set()),
])
def test_search_precision(store, query, must_include, must_exclude):
    found = set(ids(store.search_products(query, limit=10)))
    assert must_include <= found
    assert not (must_exclude & found)


@pytest.mark.parametrize("query", ["laptop", "iphone", "pizza", "xyzabc"])
def test_search_unknown_returns_nothing(store, query):
    assert store.search_products(query) == []


def test_filter_by_category_and_price(store):
    res = store.search_products(category="Sarees", max_price=3000)
    assert set(ids(res)) == {"SR02", "SR03"}


def test_filter_min_price(store):
    assert all(p["price"] >= 2500 for p in store.search_products(min_price=2500, limit=50))


@pytest.mark.parametrize("gender", ["Men", "Women", "Kids"])
def test_filter_gender(store, gender):
    res = store.search_products(gender=gender, limit=50)
    assert res and all(p["gender"] in {gender, "Unisex"} for p in res)


def test_filter_color(store):
    res = store.search_products(color="black", limit=50)
    assert res and all("black" in p["color"].lower() for p in res)


def test_filter_size_only_in_stock(store):
    res = store.search_products(query="black tshirt", size="M")
    assert "TS01" not in ids(res)          # TS01-M is out of stock in the seed


def test_limit(store):
    assert len(store.search_products(limit=3)) == 3


def test_product_fields(store):
    p = store.get_product("ts01")
    assert p["name"].startswith("Classic Crew Neck")
    assert p["discount_pct"] == 38
    assert "M" in p["sizes_out_of_stock"]
    assert p["returnable"] is True


@pytest.mark.parametrize("pid,returnable", [("AC03", False), ("IN01", False), ("SK01", False),
                                            ("SH03", False), ("SH04", False), ("SR01", True)])
def test_product_returnable_flag(store, pid, returnable):
    assert store.get_product(pid)["returnable"] is returnable


def test_get_unknown_product(store):
    with pytest.raises(StoreError) as e:
        store.get_product("ZZ99")
    assert e.value.code == "product_not_found"


@pytest.mark.parametrize("pid,size,available,msg", [
    ("TS01", "M", False, "Out of stock"), ("KI01", "L", True, "In stock"), ("TS01", "L", True, "In stock"),
])
def test_check_stock(store, pid, size, available, msg):
    r = store.check_stock(pid, size)
    assert r["available"] is available and r["message"] == msg


def test_check_stock_only_n_left(store):
    assert store.check_stock("KI01", "L", qty=3)["message"] == "Only 1 left"


def test_check_stock_size_case_and_spaces(store):
    assert store.check_stock("SR01", "free size")["sku"] == "SR01-FREESIZE"


def test_check_stock_invalid_size_lists_sizes(store):
    with pytest.raises(StoreError) as e:
        store.check_stock("JN01", "XL")
    assert e.value.code == "invalid_size" and "28" in e.value.message
