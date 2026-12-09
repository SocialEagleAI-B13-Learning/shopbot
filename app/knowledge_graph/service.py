"""Recommendation logic on top of the knowledge graph.

The graph knows RELATIONSHIPS (what pairs with what, what suits an occasion, who bought what).
The Excel store knows LIVE FACTS (price, stock right now). Every answer combines both, so ShopBot
never recommends something that is sold out.
"""
from __future__ import annotations

import logging
import re
from typing import Any

from app.config import settings
from app.knowledge_graph.backends import GraphBackend, MemoryGraph
from app.knowledge_graph.builder import build_graph_data, genders_compatible, load_kg_rules
from app.store import Store, StoreError, _clean_phone

log = logging.getLogger("shopbot.kg")

# Checked top to bottom: specific occasions (wedding, festival, hill station) before generic ones (casual).
OCCASION_SYNONYMS = {
    "Wedding": ["wedding", "marriage", "shaadi", "shadi", "kalyanam", "kalyana", "reception", "engagement",
                "sangeet", "mehendi", "vivah", "திருமணம்", "கல்யாணம்", "शादी", "विवाह"],
    "Festive": ["festive", "festival", "diwali", "deepavali", "pongal", "navratri", "durga puja", "eid", "onam",
                "puja", "pooja", "ugadi", "holi", "rakhi", "temple", "தீபாவளி", "பொங்கல்", "திருவிழா",
                "त्योहार", "दिवाली", "पूजा"],
    "Winter": ["winter", "cold", "hill station", "ooty", "kodaikanal", "manali", "shimla", "snow", "குளிர்", "सर्दी"],
    "Party": ["party", "birthday", "date", "night out", "club", "cocktail", "anniversary", "பார்ட்டி", "पार्टी"],
    "Office": ["office", "work", "interview", "meeting", "formal", "presentation", "corporate", "ஆபீஸ்",
               "அலுவலகம்", "ऑफिस", "दफ्तर"],
    "Casual": ["casual", "college", "daily", "everyday", "travel", "weekend", "trip", "outing", "gym"],
}
OUTFIT_MAIN = {"T-Shirts", "Shirts", "Customised", "Kurtas", "Kurtis", "Ethnic Sets", "Sarees", "Dresses", "Tops",
               "Jackets", "Kids Wear", "Jeans"}


def _has_word(text: str, word: str) -> bool:
    """Whole-word match, so 'holi' doesn't match 'holiday' and 'date' doesn't match 'update'."""
    return re.search(r"(?<![a-z])" + re.escape(word) + r"(?![a-z])", text) is not None


def normalize_occasion(text: str) -> str | None:
    t = str(text).strip().lower()
    for occ, words in OCCASION_SYNONYMS.items():
        if t == occ.lower() or any(_has_word(t, w) for w in words):
            return occ
    return None


def normalize_gender(text: str | None) -> str | None:
    if not text:
        return None
    t = text.strip().lower()
    if t in {"men", "man", "male", "mens", "boy", "gents", "him", "husband", "father", "brother"}:
        return "Men"
    if t in {"women", "woman", "female", "womens", "girl", "ladies", "her", "wife", "mother", "sister"}:
        return "Women"
    if t in {"kids", "kid", "child", "children", "baby", "son", "daughter"}:
        return "Kids"
    return None


class KnowledgeGraph:
    def __init__(self, backend: GraphBackend, store: Store):
        self.backend = backend
        self.store = store

    @property
    def backend_name(self) -> str:
        return self.backend.name

    # ------------------------------------------------------------------ helpers
    def _catalog(self) -> dict[str, dict]:
        """Live product facts from Excel: price, sizes in stock."""
        return {p["product_id"]: p for p in self.store.search_products(in_stock_only=False, limit=10_000)}

    @staticmethod
    def _card(p: dict, **extra: Any) -> dict:
        return {"product_id": p["product_id"], "name": p["name"], "category": p["category"], "gender": p["gender"],
                "color": p["color"], "price": p["price"], "mrp": p["mrp"], "sizes_in_stock": p["sizes_in_stock"],
                **extra}

    def _base(self, pid: str) -> dict:
        node = self.backend.product(pid)
        if not node:
            raise StoreError("product_not_found", f"I couldn't find product {pid}.")
        return node

    # ------------------------------------------------------------------ complete the look
    def complete_the_look(self, product_id: str, limit: int = 3, max_price: float | None = None) -> dict:
        base = self._base(product_id)
        live = self._catalog()
        picks, used_categories = [], set()
        candidates = [c for c in self.backend.pairs(base["id"])
                      if c["id"] in live and live[c["id"]]["sizes_in_stock"]
                      and (max_price is None or live[c["id"]]["price"] <= max_price)]
        for c in candidates:                         # one per category first, for a varied look
            if live[c["id"]]["category"] not in used_categories:
                picks.append(c)
                used_categories.add(live[c["id"]]["category"])
        picks += [c for c in candidates if c not in picks]
        out = [self._card(live[c["id"]], score=c["score"], why="; ".join(c["reasons"])) for c in picks[:limit]]
        msg = (f"Goes well with {base['name']}: " + ", ".join(f"{p['name']} (₹{p['price']})" for p in out)
               if out else f"I don't have a matching item for {base['name']} in stock right now.")
        return {"ok": True, "for": {"product_id": base["id"], "name": base["name"]}, "suggestions": out,
                "message": msg}

    # ------------------------------------------------------------------ also bought
    def customers_also_bought(self, product_id: str, limit: int = 3) -> dict:
        base = self._base(product_id)
        live = self._catalog()
        rows = [r for r in self.backend.bought_together(base["id"]) if r["id"] in live and live[r["id"]]["sizes_in_stock"]]
        source = "orders"
        out = [self._card(live[r["id"]], times_bought_together=r["weight"]) for r in rows[:limit]]
        if not out:                                   # no order history yet -> fall back to style pairs
            source = "style_match"
            out = self.complete_the_look(base["id"], limit)["suggestions"]
        return {"ok": True, "for": {"product_id": base["id"], "name": base["name"]}, "source": source,
                "suggestions": out,
                "message": ("Customers who bought this also bought: " if source == "orders" else
                            "Popular pairings for this: ") + ", ".join(p["name"] for p in out) if out else
                "No suggestions yet."}

    # ------------------------------------------------------------------ occasion
    def shop_by_occasion(self, occasion: str, gender: str | None = None, budget: float | None = None,
                         limit: int = 6) -> dict:
        occ = normalize_occasion(occasion)
        if not occ:
            options = ", ".join(load_kg_rules()["occasions"])
            raise StoreError("unknown_occasion", f"I can help with these occasions: {options}.")
        g = normalize_gender(gender) if gender else None
        live = self._catalog()

        def fits(pid: str) -> bool:
            p = live.get(pid)
            return bool(p and p["sizes_in_stock"] and (g is None or genders_compatible(g, p["gender"]))
                        and (budget is None or p["price"] <= budget))

        ids = [pid for pid in self.backend.occasion_products(occ) if fits(pid)]
        ids.sort(key=lambda pid: (live[pid]["category"] not in OUTFIT_MAIN, -live[pid]["price"]))
        items = [self._card(live[pid]) for pid in ids[:limit]]

        outfit, total = [], 0
        mains = [pid for pid in ids if live[pid]["category"] in OUTFIT_MAIN]
        if mains:
            main = live[mains[0]]
            outfit, total = [self._card(main, role="main")], main["price"]
            used = {main["category"]}
            for c in self.backend.pairs(main["product_id"]):
                p = live.get(c["id"])
                if (p and p["sizes_in_stock"] and p["category"] not in used
                        and (budget is None or total + p["price"] <= budget)):
                    outfit.append(self._card(p, role="add-on", why="; ".join(c["reasons"])))
                    used.add(p["category"])
                    total += p["price"]
                if len(outfit) == 3:
                    break
        msg = (f"{occ} look: " + " + ".join(f"{o['name']} (₹{o['price']})" for o in outfit) + f" = ₹{total:,}"
               if outfit else f"I couldn't find {occ.lower()} picks{' in your budget' if budget else ''} right now.")
        return {"ok": True, "occasion": occ, "gender": g, "budget": budget, "items": items,
                "outfit": {"items": outfit, "total": total}, "message": msg}

    # ------------------------------------------------------------------ personal picks
    def recommend_for_me(self, email: str, phone: str | None = None, limit: int = 4) -> dict:
        """Personal picks from past purchases. Purchase history is used ONLY when the phone number
        matches the customer record (same privacy rule as order lookups)."""
        live = self._catalog()
        email = str(email).strip().lower()
        verified = bool(phone) and self._verify_customer(email, phone)
        history = self.backend.customer_products(email) if verified else []

        if not history:
            picks = [p for p in live.values() if "bestseller" in str(p["tags"]) and p["sizes_in_stock"]]
            picks.sort(key=lambda p: -p["price"])
            out = [self._card(p, why="Bestseller") for p in picks[:limit]]
            note = ("" if verified or not phone else " (I couldn't verify your phone number, so these are our bestsellers.)")
            return {"ok": True, "personalised": False, "suggestions": out,
                    "message": "Our bestsellers: " + ", ".join(p["name"] for p in out) + note}

        genders = [live[p]["gender"] for p in history if p in live]
        scores: dict[str, float] = {}
        why: dict[str, str] = {}
        for pid in history:
            for c in self.backend.pairs(pid):
                scores[c["id"]] = scores.get(c["id"], 0) + c["score"]
                why.setdefault(c["id"], f"Goes with your {live.get(pid, {}).get('name', pid)}")
            for r in self.backend.bought_together(pid):
                scores[r["id"]] = scores.get(r["id"], 0) + 2 * r["weight"]
                why.setdefault(r["id"], "Often bought with items you own")
        ranked = [pid for pid, _ in sorted(scores.items(), key=lambda x: (-x[1], x[0]))
                  if pid not in history and pid in live and live[pid]["sizes_in_stock"]
                  and (not genders or any(genders_compatible(g, live[pid]["gender"]) for g in genders))]
        out = [self._card(live[pid], why=why[pid]) for pid in ranked[:limit]]
        return {"ok": True, "personalised": True, "suggestions": out,
                "message": "Picked for you: " + ", ".join(f"{p['name']} - {p['why']}" for p in out)}

    def _verify_customer(self, email: str, phone: str) -> bool:
        with self.store.db.session() as s:
            c = s.first("Customers", email=email)
            if c and _clean_phone(c["phone"]) == _clean_phone(phone):
                return True
            return any(_clean_phone(o["phone"]) == _clean_phone(phone) for o in s.find("Orders", customer_email=email))

    # ------------------------------------------------------------------ learning + visuals
    def record_order(self, email: str, name: str, product_ids: list[str]) -> None:
        """Called after a new order so recommendations learn immediately."""
        try:
            self.backend.add_order(email, name, product_ids)
        except Exception as exc:  # noqa: BLE001 - recommendations must never block an order
            log.warning("Could not record order in graph: %s", exc)

    def neighborhood(self, product_id: str) -> dict:
        self._base(product_id)
        return {"ok": True, **self.backend.neighborhood(product_id)}

    def stats(self) -> dict:
        return {"ok": True, "backend": self.backend_name, "counts": self.backend.stats()}

    def occasions(self) -> list[str]:
        return list(load_kg_rules()["occasions"])


# ============================================================================== factory
def make_backend(kind: str | None = None) -> GraphBackend:
    """KG_BACKEND=auto (default): Neo4j if reachable, otherwise in-memory. neo4j / memory force one."""
    kind = (kind or settings.kg_backend or "auto").lower()
    if kind == "memory":
        return MemoryGraph()
    if kind in {"neo4j", "auto"}:
        if not settings.neo4j_uri:
            if kind == "neo4j":
                raise RuntimeError("KG_BACKEND=neo4j but NEO4J_URI is not set in .env")
            return MemoryGraph()
        from app.knowledge_graph.backends import Neo4jGraph
        try:
            g = Neo4jGraph(settings.neo4j_uri, settings.neo4j_username, settings.neo4j_password,
                           settings.neo4j_database or None)
            g.ping()
            return g
        except Exception as exc:  # noqa: BLE001
            if kind == "neo4j":
                raise RuntimeError(f"Cannot connect to Neo4j at {settings.neo4j_uri}: {exc}") from exc
            log.warning("Neo4j unreachable (%s) - using in-memory knowledge graph", exc)
            return MemoryGraph()
    raise ValueError(f"Unknown KG_BACKEND {kind!r} (use auto, neo4j or memory)")


def open_graph(store: Store | None = None, backend: GraphBackend | None = None, rebuild: bool = False) -> KnowledgeGraph:
    """Connect (or build) the graph. Memory graphs are always built from Excel; a Neo4j graph is built
    when empty or when rebuild=True (python scripts/build_graph.py)."""
    store = store or Store()
    backend = backend or make_backend()
    if rebuild or backend.name == "memory" or not backend.stats().get("Product"):
        backend.load(build_graph_data(store.db.path))
    return KnowledgeGraph(backend, store)
