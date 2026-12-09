"""Step 5: FAQ documents, RAG index and the search_faq MCP tool.

Retrieval tests use the offline LocalHashEmbedder (free, deterministic). With OpenAI embeddings the
search is semantic and multilingual, so it only gets better.
"""
import copy

import pytest
from mcp.shared.memory import create_connected_server_and_client_session

import mcp_server.server as srv
from app.config import rules
from rag.documents import PLACEHOLDER, chunk_markdown, fingerprint, load_chunks, render
from rag.embeddings import LocalHashEmbedder, OpenAIEmbedder, get_embedder
from rag.index import FAQIndex

DOCS = {"shipping-delivery", "returns-exchanges", "payments-refunds", "orders-cancellation", "size-guide",
        "product-care", "account-privacy-security", "contact-support", "about-shopbot"}


@pytest.fixture(scope="module")
def chunks():
    return load_chunks()


@pytest.fixture(scope="module")
def index(tmp_path_factory):
    idx = FAQIndex(tmp_path_factory.mktemp("chroma"), LocalHashEmbedder())
    idx.build()
    return idx


# =============================================================== documents
def test_all_docs_loaded(chunks):
    assert {c.doc for c in chunks} == DOCS
    assert len(chunks) >= 60


def test_no_placeholders_left(chunks):
    assert not [c.id for c in chunks if PLACEHOLDER.search(c.text) or "{{" in c.text]


def test_chunk_ids_unique(chunks):
    assert len({c.id for c in chunks}) == len(chunks)


def test_chunks_have_title_and_question(chunks):
    for c in chunks:
        assert c.title and c.section.endswith("?") and c.text.startswith(f"{c.title} - {c.section}")


@pytest.mark.parametrize("doc_id,expected", [
    ("returns-exchanges::what-is-your-return-policy", f"{rules['returns']['return_window_days']} days"),
    ("returns-exchanges::can-i-exchange-an-item-for-a-different-size", f"{rules['returns']['exchange_window_days']} days"),
    ("shipping-delivery::how-much-does-shipping-cost", "₹999"),
    ("shipping-delivery::how-much-does-shipping-cost", "₹79"),
    ("shipping-delivery::do-you-offer-express-or-same-day-delivery", "₹149"),
    ("shipping-delivery::how-long-does-delivery-take", "2-3 business days"),
    ("shipping-delivery::how-long-does-delivery-take", "Coimbatore"),
    ("payments-refunds::is-cash-on-delivery-cod-available", "₹5,000"),
    ("payments-refunds::is-cash-on-delivery-cod-available", "₹49"),
    ("payments-refunds::how-long-do-refunds-take", "48 hours"),
    ("orders-cancellation::is-there-a-minimum-order-value", "₹199"),
    ("orders-cancellation::can-i-cancel-my-order", "Packed"),
    ("contact-support::what-are-your-support-hours", "9:00 AM - 9:00 PM IST"),
    ("contact-support::how-quickly-will-support-respond", "15 minutes"),
    ("returns-exchanges::which-items-cannot-be-returned", "Innerwear, Socks"),
])
def test_faq_numbers_come_from_business_rules(chunks, doc_id, expected):
    text = {c.id: c.text for c in chunks}[doc_id]
    assert expected in text


def test_rule_change_flows_into_faq():
    changed = copy.deepcopy(rules)
    changed["returns"]["return_window_days"] = 14
    text = render("Return within {{returns.return_window_days}} days.", changed)
    assert text == "Return within 14 days."


@pytest.mark.parametrize("template,expected", [
    ("{{store.name}}", "ShopBot"), ("{{shipping.delivery_days.tier2|range}}", "4-5"),
    ("{{payment.cod.max_order_value|money}}", "₹5,000"), ("{{payment.modes|join}}", "UPI, Card, NetBanking, COD"),
    ("{{returns.condition|lower}}", "unused, unwashed, with original tags and packaging"),
    ("{{ store.name }}", "ShopBot"),
])
def test_render_filters(template, expected):
    assert render(template) == expected


def test_render_unknown_placeholder():
    with pytest.raises(KeyError):
        render("{{returns.nonsense}}")


def test_render_unknown_filter():
    with pytest.raises(ValueError):
        render("{{store.name|shout}}")


def test_chunk_markdown():
    md = "# Title\n\n### Q one?\nAnswer one.\n\n### Q two?\nAnswer two.\n### Empty?\n"
    cs = chunk_markdown("doc", md)
    assert [c.section for c in cs] == ["Q one?", "Q two?"] and cs[0].id == "doc::q-one"
    assert cs[0].source == "Title > Q one?"


def test_duplicate_questions_rejected(tmp_path):
    (tmp_path / "a.md").write_text("# A\n### Same?\nx\n### Same?\ny\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_chunks(tmp_path)


def test_fingerprint_changes(chunks):
    assert fingerprint(chunks, "a") != fingerprint(chunks, "b")
    assert fingerprint(chunks, "a") != fingerprint(chunks[:-1], "a")
    assert fingerprint(chunks, "a") == fingerprint(chunks, "a")


# =============================================================== embeddings
def test_local_embedder_normalised_and_deterministic():
    e = LocalHashEmbedder(dim=256)
    a, b = e.embed(["refund policy", "refund policy"])
    assert len(a) == 256 and a == b and abs(sum(x * x for x in a) - 1) < 1e-9


def test_local_embedder_synonyms():
    e = LocalHashEmbedder()
    q, same, other = e.embed(["money back", "refund", "shoe size"])
    dot = lambda x, y: sum(i * j for i, j in zip(x, y))
    assert dot(q, same) > dot(q, other)


@pytest.mark.parametrize("provider,key,cls", [("local", "sk-x", LocalHashEmbedder), ("auto", "", LocalHashEmbedder),
                                              ("openai", "sk-x", OpenAIEmbedder), ("auto", "sk-x", OpenAIEmbedder)])
def test_get_embedder(monkeypatch, provider, key, cls):
    import rag.embeddings as emb
    from app.config import Settings
    monkeypatch.setenv("OPENAI_API_KEY", key)
    monkeypatch.setattr(emb, "settings", Settings())
    assert isinstance(get_embedder(provider), cls)


def test_get_embedder_unknown():
    with pytest.raises(ValueError):
        get_embedder("magic")


# =============================================================== index
def test_index_build_is_incremental(tmp_path):
    idx = FAQIndex(tmp_path, LocalHashEmbedder())
    first, second = idx.build(), idx.build()
    assert first["rebuilt"] and not second["rebuilt"] and first["docs"] == 9
    assert idx.is_current()


def test_index_rebuilds_for_new_embedder(tmp_path):
    FAQIndex(tmp_path, LocalHashEmbedder(4096)).build()
    assert FAQIndex(tmp_path, LocalHashEmbedder(512)).build()["rebuilt"]


def test_index_force_rebuild(tmp_path):
    idx = FAQIndex(tmp_path, LocalHashEmbedder())
    idx.build()
    assert idx.build(force=True)["rebuilt"]


def test_index_rebuilds_when_docs_change(tmp_path):
    faq = tmp_path / "faq"
    faq.mkdir()
    (faq / "x.md").write_text("# X\n### One?\nfirst\n", encoding="utf-8")
    idx = FAQIndex(tmp_path / "db", LocalHashEmbedder(), faq_dir=faq)
    idx.build()
    (faq / "x.md").write_text("# X\n### One?\nchanged\n", encoding="utf-8")
    assert idx.build()["rebuilt"]


def test_search_auto_builds_empty_index(tmp_path):
    r = FAQIndex(tmp_path, LocalHashEmbedder()).search("shipping charges")
    assert r["answer_found"]


def test_search_empty_query(index):
    assert index.search("   ")["error"] == "empty_query"


def test_search_result_shape(index):
    r = index.search("how much does shipping cost", k=3)
    top = r["results"][0]
    assert set(top) == {"text", "title", "section", "doc", "source", "score"}
    assert r["sources"][0] == top["source"] and 0 < top["score"] <= 1


@pytest.mark.parametrize("query", ["what is the capital of france", "bitcoin price today", "write me a poem",
                                   "who won the cricket match", "python list comprehension"])
def test_off_topic_finds_nothing(index, query):
    r = index.search(query)
    assert r["answer_found"] is False and "support team" in r["message"]


# Retrieval quality: customer phrasing -> the FAQ document that answers it (top 3)
RETRIEVAL_CASES = [
    ("how long do refunds take", "payments-refunds"),
    ("when will I get my money back", "payments-refunds"),
    ("can I pay cash on delivery", "payments-refunds"),
    ("is COD available", "payments-refunds"),
    ("what payment methods do you accept", "payments-refunds"),
    ("money deducted but order not placed", "payments-refunds"),
    ("do you offer EMI", "payments-refunds"),
    ("is GST included in price", "payments-refunds"),
    ("what is your return policy", "returns-exchanges"),
    ("how do I return a kurti", "returns-exchanges"),
    ("which items cannot be returned", "returns-exchanges"),
    ("can I exchange for a bigger size", "returns-exchanges"),
    ("I received a damaged item", "returns-exchanges"),
    ("wrong product delivered", "returns-exchanges"),
    ("is return pickup free", "returns-exchanges"),
    ("how long does delivery take", "shipping-delivery"),
    ("shipping charges", "shipping-delivery"),
    ("do you have express delivery", "shipping-delivery"),
    ("how can I track my order", "shipping-delivery"),
    ("my order is late", "shipping-delivery"),
    ("can I change my delivery address", "shipping-delivery"),
    ("do you ship outside india", "shipping-delivery"),
    ("what does out for delivery mean", "shipping-delivery"),
    ("can I cancel my order", "orders-cancellation"),
    ("minimum order value", "orders-cancellation"),
    ("how many items can I order", "orders-cancellation"),
    ("why do you need my email to show my order", "orders-cancellation"),
    ("add items to existing order", "orders-cancellation"),
    ("jeans size chart", "size-guide"),
    ("what size t-shirt for 40 inch chest", "size-guide"),
    ("shoe sizes", "size-guide"),
    ("kids sizes by age", "size-guide"),
    ("are sarees free size", "size-guide"),
    ("how to wash silk saree", "product-care"),
    ("will the colour bleed", "product-care"),
    ("how to care for leather bag", "product-care"),
    ("are your products genuine", "product-care"),
    ("will you ask for my OTP", "account-privacy-security"),
    ("do you store my card number", "payments-refunds"),
    ("how do I delete my data", "account-privacy-security"),
    ("do I need an account", "account-privacy-security"),
    ("I want to talk to a human", "contact-support"),
    ("what are your support hours", "contact-support"),
    ("how do I raise a complaint", "contact-support"),
    ("ticket status", "contact-support"),
    ("which languages do you support", "contact-support"),
    ("do you have a physical store", "about-shopbot"),
    ("gift wrapping", "about-shopbot"),
]


@pytest.mark.parametrize("query,doc", RETRIEVAL_CASES)
def test_retrieval_top3(index, query, doc):
    r = index.search(query, k=3)
    assert doc in [x["doc"] for x in r["results"]], [x["source"] for x in r["results"]]


def test_retrieval_top1_accuracy(index):
    hits = 0
    for q, d in RETRIEVAL_CASES:
        results = index.search(q, k=1)["results"]
        hits += bool(results) and results[0]["doc"] == d
    assert hits / len(RETRIEVAL_CASES) >= 0.8


# =============================================================== MCP tool
@pytest.fixture
def faq_env(tmp_path, monkeypatch):
    monkeypatch.setenv("CHROMA_DIR", str(tmp_path / "chroma"))
    monkeypatch.setenv("EMBEDDINGS_PROVIDER", "local")
    srv._faq = None
    yield
    srv._faq = None


async def faq_call(args):
    async with create_connected_server_and_client_session(srv.mcp._mcp_server) as c:
        r = await c.call_tool("search_faq", args)
    return r


async def test_mcp_search_faq(faq_env):
    r = (await faq_call({"query": "how long do refunds take"})).structuredContent
    assert r["answer_found"] and "payments-refunds" in [x["doc"] for x in r["results"]]


async def test_mcp_search_faq_k_capped(faq_env):
    r = (await faq_call({"query": "delivery", "k": 50})).structuredContent
    assert len(r["results"]) <= 5


async def test_mcp_search_faq_off_topic(faq_env):
    assert (await faq_call({"query": "capital of france"})).structuredContent["answer_found"] is False


async def test_mcp_search_faq_failure_is_safe(faq_env, monkeypatch):
    monkeypatch.setattr(srv, "get_faq_index", lambda: (_ for _ in ()).throw(RuntimeError("chroma broke")))
    r = (await faq_call({"query": "refund"})).structuredContent
    assert r["error"] == "faq_unavailable" and r["answer_found"] is False


async def test_mcp_search_faq_is_read_only():
    async with create_connected_server_and_client_session(srv.mcp._mcp_server) as c:
        tool = {t.name: t for t in (await c.list_tools()).tools}["search_faq"]
    assert tool.annotations.readOnlyHint is True
