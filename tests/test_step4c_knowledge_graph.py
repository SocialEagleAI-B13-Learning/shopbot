"""Step 4c: product knowledge graph - rules, builder, recommendations, Neo4j/memory backends, MCP tools.

Backend contract tests run on the in-memory graph everywhere, and ALSO on Neo4j when NEO4J_URI in
.env points to a running database (they use the separate label :ShopBotTest, so your real
:ShopBot graph is never touched).
"""
import asyncio

import pytest
from mcp.shared.memory import create_connected_server_and_client_session

import mcp_server.server as srv
from app.config import settings
from app.knowledge_graph.backends import LABEL_RE, MemoryGraph
from app.knowledge_graph.builder import (build_graph_data, genders_compatible, load_kg_rules, pair_score,
                                         product_occasions, product_styles)
from app.knowledge_graph.service import KnowledgeGraph, make_backend, normalize_gender, normalize_occasion
from app.store import StoreError

PRIYA, PRIYA_PHONE = "priya@example.com", "9840012345"


@pytest.fixture
def data(store_path):
    return build_graph_data(store_path)


@pytest.fixture
def products(data):
    return {p["id"]: p for p in data.products}


@pytest.fixture
def kg(store):
    backend = MemoryGraph()
    backend.load(build_graph_data(store.db.path))
    return KnowledgeGraph(backend, store)


# =============================================================== rules and builder
def test_counts(data):
    c = data.counts()
    assert (c["Product"], c["Category"], c["Occasion"], c["Customer"]) == (40, 18, 6, 8)
    assert c["IN_CATEGORY"] == c["HAS_COLOR"] == 40
    assert c["PAIRS_WITH"] > 80


@pytest.mark.parametrize("pid,styles", [
    ("KI01", ["ethnic"]), ("SR01", ["ethnic"]), ("TS01", ["casual"]), ("DR02", ["party"]),
    ("SH01", ["formal"]), ("AC01", ["formal", "party", "versatile"]), ("AC02", ["formal", "versatile"]), ("FW04", ["ethnic"]),
])
def test_styles(products, pid, styles):
    assert products[pid]["styles"] == styles


@pytest.mark.parametrize("pid,occasion", [
    ("SR01", "Wedding"), ("SR01", "Festive"), ("KI01", "Festive"), ("SH01", "Office"), ("DR02", "Party"),
    ("TS01", "Casual"), ("JK02", "Winter"), ("KT02", "Wedding"), ("AC03", "Wedding"),
])
def test_occasions(products, pid, occasion):
    assert occasion in products[pid]["occasions"]


@pytest.mark.parametrize("a,b,ok", [
    ("KI01", "AC03", True),    # kurti + jhumkas
    ("KI01", "FW04", True),    # kurti + Kolhapuri
    ("SR01", "AC03", True),    # saree + jhumkas
    ("TS01", "JN01", True),    # tee + jeans
    ("DR02", "FW03", True),    # party dress + block heels
    ("KI01", "FW01", False),   # ethnic kurti + running shoes: style clash
    ("TS01", "JN03", False),   # men's tee + women's jeans: gender
    ("FW04", "SK01", False),   # Kolhapuri + socks
    ("KD01", "JN01", False),   # kids + adult
    ("KI01", "KI01", False),   # itself
    ("AC03", "KI01", False),   # rules are directional (jewellery doesn't "need" a kurti)
])
def test_pair_rules(products, a, b, ok):
    assert (pair_score(products[a], products[b]) is not None) is ok


def test_pair_score_reasons(products):
    score, reasons = pair_score(products["KI01"], products["AC03"])
    assert score == 2.8
    assert any("ethnic" in r for r in reasons) and any("Festive" in r for r in reasons)


@pytest.mark.parametrize("a,b,ok", [("Men", "Men", True), ("Men", "Unisex", True), ("Women", "Unisex", True),
                                    ("Men", "Women", False), ("Kids", "Kids", True), ("Kids", "Unisex", False)])
def test_genders_compatible(a, b, ok):
    assert genders_compatible(a, b) is ok


def test_every_pair_edge_respects_rules(data, products):
    rules = load_kg_rules()
    for e in data.pairs_with:
        a, b = products[e["a"]], products[e["b"]]
        assert b["category"] in rules["pairs_with"][a["category"]]
        assert genders_compatible(a["gender"], b["gender"])


def test_bought_together_canonical_and_excludes_cancelled(data):
    assert all(r["a"] < r["b"] for r in data.bought_together)
    pairs = {(r["a"], r["b"]) for r in data.bought_together}
    assert ("FW04", "KI01") in pairs
    assert ("TP02", "TS05") not in pairs          # SB10012 was cancelled


def test_styles_occasions_helpers_on_raw_product():
    raw = {"name": "Silk Wedding Kurta", "category": "Kurtas", "tags": "festive"}
    assert product_styles(raw) == ["ethnic"]
    assert set(product_occasions(raw)) >= {"Festive", "Wedding"}


# =============================================================== language understanding
@pytest.mark.parametrize("text,occ", [
    ("wedding", "Wedding"), ("my cousin's shaadi", "Wedding"), ("kalyanam", "Wedding"), ("திருமணம்", "Wedding"),
    ("शादी", "Wedding"), ("Diwali", "Festive"), ("pongal function", "Festive"), ("दिवाली पूजा", "Festive"),
    ("job interview", "Office"), ("office party", "Party"), ("birthday", "Party"), ("date night", "Party"),
    ("ooty trip", "Winter"), ("manali holiday", "Winter"), ("weekend trip", "Casual"), ("college", "Casual"),
    ("graduation", None), ("update me", None), ("network event", None),
])
def test_normalize_occasion(text, occ):
    assert normalize_occasion(text) == occ


@pytest.mark.parametrize("text,g", [("women", "Women"), ("ladies", "Women"), ("wife", "Women"), ("men", "Men"),
                                    ("husband", "Men"), ("kids", "Kids"), ("daughter", "Kids"), ("alien", None)])
def test_normalize_gender(text, g):
    assert normalize_gender(text) == g


# =============================================================== recommendations
def test_complete_the_look(kg):
    r = kg.complete_the_look("KI01")
    ids = [s["product_id"] for s in r["suggestions"]]
    assert ids[:2] == ["AC03", "FW04"] and len({s["category"] for s in r["suggestions"]}) == len(ids)
    assert all(s["why"] for s in r["suggestions"])


def test_complete_the_look_max_price(kg):
    assert [s["product_id"] for s in kg.complete_the_look("KI01", max_price=500)["suggestions"]] == ["AC03"]


def test_complete_the_look_skips_sold_out(kg, store_path):
    from app.excel_db import ExcelDB
    with ExcelDB(store_path).session(write=True) as s:
        row = s.first("Products", sku="AC03-ONESIZE")
        s.update("Products", row["_row"], {"stock": 0})
    assert "AC03" not in [x["product_id"] for x in kg.complete_the_look("KI01")["suggestions"]]


def test_complete_the_look_unknown(kg):
    with pytest.raises(StoreError):
        kg.complete_the_look("ZZ99")


def test_also_bought_from_orders(kg):
    r = kg.customers_also_bought("KI01")
    assert r["source"] == "orders" and r["suggestions"][0]["product_id"] == "FW04"


def test_also_bought_falls_back_to_style(kg):
    r = kg.customers_also_bought("SR01")
    assert r["source"] == "style_match" and r["suggestions"]


@pytest.mark.parametrize("occasion,gender,budget", [
    ("wedding", "women", 8000), ("Diwali", "men", 3000), ("party", "women", 4000), ("office", None, None),
    ("ooty trip", "men", None), ("casual", "kids", 2000),
])
def test_shop_by_occasion_respects_filters(kg, occasion, gender, budget):
    r = kg.shop_by_occasion(occasion, gender, budget)
    want = normalize_gender(gender) if gender else None
    for item in r["items"] + r["outfit"]["items"]:
        if want:
            assert genders_compatible(want, item["gender"])
        if budget:
            assert item["price"] <= budget
    if budget:
        assert r["outfit"]["total"] <= budget
    assert r["outfit"]["total"] == sum(i["price"] for i in r["outfit"]["items"])


def test_wedding_outfit_is_complete(kg):
    r = kg.shop_by_occasion("cousin's wedding", "women", 9000)
    cats = [i["category"] for i in r["outfit"]["items"]]
    assert cats[0] == "Sarees" and "Accessories-Jewellery" in cats and r["outfit"]["items"][0]["role"] == "main"


def test_unknown_occasion(kg):
    with pytest.raises(StoreError) as e:
        kg.shop_by_occasion("graduation")
    assert e.value.code == "unknown_occasion"


def test_recommend_verified(kg):
    r = kg.recommend_for_me(PRIYA, PRIYA_PHONE)
    assert r["personalised"] and r["suggestions"]
    assert "KI01" not in [s["product_id"] for s in r["suggestions"]]          # not something she owns


@pytest.mark.parametrize("phone", [None, "9999999999"])
def test_recommend_unverified_gets_bestsellers(kg, phone):
    r = kg.recommend_for_me(PRIYA, phone)
    assert r["personalised"] is False and all(s["why"] == "Bestseller" for s in r["suggestions"])


def test_recommend_new_customer(kg):
    assert kg.recommend_for_me("new@example.com", "9000000000")["personalised"] is False


def test_record_order_teaches_graph(kg):
    assert kg.customers_also_bought("SR02")["source"] == "style_match"
    kg.record_order("new@example.com", "New", ["SR02", "AC01"])
    r = kg.customers_also_bought("SR02")
    assert r["source"] == "orders" and r["suggestions"][0]["product_id"] == "AC01"


def test_record_order_never_raises(kg, monkeypatch):
    monkeypatch.setattr(kg.backend, "add_order", lambda *a: (_ for _ in ()).throw(RuntimeError("db down")))
    kg.record_order("x@example.com", "X", ["TS01"])        # no exception


def test_neighborhood_and_stats(kg):
    n = kg.neighborhood("KI01")
    types = {e["type"] for e in n["edges"]}
    assert {"IN_CATEGORY", "HAS_COLOR", "SUITS", "PAIRS_WITH", "BOUGHT", "BOUGHT_TOGETHER"} <= types
    assert kg.stats()["counts"]["Product"] == 40 and kg.stats()["backend"] == "memory"


# =============================================================== backend contract (memory + Neo4j)
def _neo4j_or_skip():
    if not settings.neo4j_uri:
        pytest.skip("NEO4J_URI not set - Neo4j contract tests skipped")
    from app.knowledge_graph.backends import Neo4jGraph
    try:
        g = Neo4jGraph(settings.neo4j_uri, settings.neo4j_username, settings.neo4j_password,
                       settings.neo4j_database or None, namespace="ShopBotTest", connect_timeout=3)
        g.ping()
        return g
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"Neo4j not reachable: {exc}")


@pytest.fixture(params=["memory", "neo4j"])
def backend(request, data):
    g = MemoryGraph() if request.param == "memory" else _neo4j_or_skip()
    g.load(data)
    yield g
    if request.param == "neo4j":
        g.clear()
    g.close()


def test_contract_counts(backend, data):
    assert backend.stats() == {k: v for k, v in data.counts().items() if v}


def test_contract_product(backend):
    p = backend.product("ki01")
    assert p["name"] == "Anarkali Printed Kurti" and p["styles"] == ["ethnic"]
    assert backend.product("ZZ99") is None


def test_contract_pairs_match_builder(backend, data):
    for pid in ("KI01", "TS01", "SR01", "DR02"):
        expected = sorted(({"id": e["b"], "score": e["score"], "reasons": e["reasons"]}
                           for e in data.pairs_with if e["a"] == pid), key=lambda r: (-r["score"], r["id"]))
        assert backend.pairs(pid) == expected


def test_contract_bought_together_both_directions(backend):
    assert backend.bought_together("KI01") == [{"id": "FW04", "weight": 1}]
    assert backend.bought_together("FW04") == [{"id": "KI01", "weight": 1}]


def test_contract_occasion_and_customer(backend):
    assert "SR01" in backend.occasion_products("Wedding")
    assert backend.occasion_products("Moonwalk") == []
    assert set(backend.customer_products(PRIYA)) == {"KI01", "FW04", "SR01", "AC01"}


def test_contract_add_order(backend):
    backend.add_order("New@Example.com", "New", ["SR02", "AC01", "AC01"])
    backend.add_order("new@example.com", "New", ["SR02", "AC01"])
    assert backend.bought_together("SR02") == [{"id": "AC01", "weight": 2}]
    assert backend.customer_products("new@example.com") == ["AC01", "SR02"]


def test_contract_neighborhood(backend):
    n = backend.neighborhood("KI01")
    assert any(x["id"] == "Product:KI01" for x in n["nodes"])
    assert sum(1 for e in n["edges"] if e["type"] == "PAIRS_WITH") >= 3
    assert backend.neighborhood("ZZ99") == {"nodes": [], "edges": []}


def test_contract_service_results_identical(data, store):
    """The same recommendation on memory and Neo4j (skips when Neo4j is not configured)."""
    neo = _neo4j_or_skip()
    try:
        neo.load(data)
        mem = MemoryGraph()
        mem.load(data)
        a, b = KnowledgeGraph(mem, store), KnowledgeGraph(neo, store)
        for pid in ("KI01", "TS01", "SR01"):
            assert a.complete_the_look(pid) == b.complete_the_look(pid)
        assert a.shop_by_occasion("wedding", "women", 8000) == b.shop_by_occasion("wedding", "women", 8000)
        assert a.recommend_for_me(PRIYA, PRIYA_PHONE) == b.recommend_for_me(PRIYA, PRIYA_PHONE)
    finally:
        neo.clear()
        neo.close()


# =============================================================== backend selection
def _settings(monkeypatch, **env):
    import app.knowledge_graph.service as svc
    from app.config import Settings
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(svc, "settings", Settings())


def test_make_backend_memory(monkeypatch):
    _settings(monkeypatch, KG_BACKEND="memory")
    assert make_backend().name == "memory"


def test_make_backend_auto_without_uri(monkeypatch):
    _settings(monkeypatch, KG_BACKEND="auto", NEO4J_URI="")
    assert make_backend().name == "memory"


def test_make_backend_auto_unreachable_falls_back(monkeypatch):
    _settings(monkeypatch, KG_BACKEND="auto", NEO4J_URI="bolt://127.0.0.1:1", NEO4J_PASSWORD="x")
    assert make_backend().name == "memory"


def test_make_backend_forced_neo4j_unreachable(monkeypatch):
    _settings(monkeypatch, KG_BACKEND="neo4j", NEO4J_URI="bolt://127.0.0.1:1", NEO4J_PASSWORD="x")
    with pytest.raises(RuntimeError):
        make_backend()


def test_make_backend_unknown(monkeypatch):
    with pytest.raises(ValueError):
        make_backend("oracle")


@pytest.mark.parametrize("label,ok", [("ShopBot", True), ("ShopBotTest", True), ("bad label", False),
                                      ("x) DETACH DELETE n //", False), ("1abc", False)])
def test_namespace_label_validation(label, ok):
    assert bool(LABEL_RE.match(label)) is ok


def test_neo4j_rejects_bad_namespace():
    from app.knowledge_graph.backends import Neo4jGraph
    with pytest.raises(ValueError):
        Neo4jGraph("bolt://127.0.0.1:1", "neo4j", "x", namespace="x) DETACH DELETE n //")


def test_neo4j_password_masked(monkeypatch):
    from app.config import Settings
    monkeypatch.setenv("NEO4J_PASSWORD", "supersecret99")
    assert Settings().masked()["neo4j_password"] == "****et99"


# =============================================================== MCP tools
@pytest.fixture
def mcp_env(store_path, monkeypatch):
    monkeypatch.setenv("STORE_EXCEL_PATH", str(store_path))
    monkeypatch.setenv("KG_BACKEND", "memory")
    import app.knowledge_graph.service as svc
    from app.config import Settings
    monkeypatch.setattr(svc, "settings", Settings())
    srv._kg = None
    return store_path


async def mcall(name, args):
    async with create_connected_server_and_client_session(srv.mcp._mcp_server) as c:
        return (await c.call_tool(name, args)).structuredContent


@pytest.mark.parametrize("tool,args,check", [
    ("complete_the_look", {"product_id": "KI01"}, lambda r: r["suggestions"][0]["product_id"] == "AC03"),
    ("customers_also_bought", {"product_id": "KI01"}, lambda r: r["source"] == "orders"),
    ("shop_by_occasion", {"occasion": "Diwali", "gender": "men"}, lambda r: r["occasion"] == "Festive"),
    ("recommend_for_me", {"email": PRIYA, "phone": PRIYA_PHONE}, lambda r: r["personalised"]),
    ("shop_by_occasion", {"occasion": "graduation"}, lambda r: r["error"] == "unknown_occasion"),
    ("complete_the_look", {"product_id": "ZZ99"}, lambda r: r["error"] == "product_not_found"),
])
async def test_graph_mcp_tools(mcp_env, tool, args, check):
    assert check(await mcall(tool, args))


async def test_place_order_teaches_graph_via_mcp(mcp_env):
    before = await mcall("customers_also_bought", {"product_id": "SR02"})
    assert before["source"] == "style_match"
    await mcall("place_order", {"session_id": "kg", "name": "Kg Buyer", "email": "kg@example.com",
                                "phone": "9876500011", "city": "Chennai", "address": "2 Road", "pincode": "600001",
                                "payment_mode": "UPI", "items": [{"product_id": "SR02", "size": "Free Size"},
                                                                 {"product_id": "AC01", "size": "One Size"}]})
    after = await mcall("customers_also_bought", {"product_id": "SR02"})
    assert after["source"] == "orders" and after["suggestions"][0]["product_id"] == "AC01"


async def test_graph_failure_falls_back_to_memory(mcp_env):
    class BrokenNeo4j(MemoryGraph):
        name = "neo4j"

        def pairs(self, pid):
            raise ConnectionError("Neo4j went away")

    broken = BrokenNeo4j()
    broken.load(build_graph_data(mcp_env))
    srv._kg = KnowledgeGraph(broken, srv.get_store())
    srv._kg_path = srv.get_store().db.path
    r = await mcall("complete_the_look", {"product_id": "KI01"})
    assert r["ok"] and srv._kg.backend_name == "memory"


# =============================================================== agent wiring
def test_order_agent_has_graph_tools():
    from agents.order_agent import ORDER_TOOLS
    assert {"complete_the_look", "customers_also_bought", "shop_by_occasion", "recommend_for_me"} <= set(ORDER_TOOLS)


def test_prompt_teaches_recommendations():
    from agents.prompts import order_agent_prompt
    p = order_agent_prompt()
    assert "complete_the_look" in p and "shop_by_occasion" in p and "Never add it without" in p
