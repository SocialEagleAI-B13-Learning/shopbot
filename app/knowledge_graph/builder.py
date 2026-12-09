"""Builds the ShopBot knowledge graph (nodes + relationships) from store.xlsx and the KG rules.

Graph model
-----------
  (:Product {id, name, category, gender, color, price, mrp, tags, styles, occasions})
  (:Category {name})   (:Color {name})   (:Occasion {name})   (:Customer {email, name, customer_id})

  (Product)-[:IN_CATEGORY]->(Category)
  (Product)-[:HAS_COLOR]->(Color)
  (Product)-[:SUITS]->(Occasion)
  (Product)-[:PAIRS_WITH {score, reasons}]->(Product)      "completes the look"
  (Customer)-[:BOUGHT {times}]->(Product)
  (Product)-[:BOUGHT_TOGETHER {weight}]->(Product)          stored once (a < b), read both ways

The output is plain Python (GraphData), so the same data loads into Neo4j or into memory.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import yaml

from app.config import ROOT_DIR
from app.excel_db import ExcelDB


@lru_cache
def load_kg_rules(path: Path | None = None) -> dict:
    with open(path or ROOT_DIR / "config" / "knowledge_graph.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


@dataclass
class GraphData:
    products: list[dict] = field(default_factory=list)
    categories: list[str] = field(default_factory=list)
    colors: list[str] = field(default_factory=list)
    occasions: list[str] = field(default_factory=list)
    customers: list[dict] = field(default_factory=list)
    in_category: list[dict] = field(default_factory=list)      # {pid, name}
    has_color: list[dict] = field(default_factory=list)        # {pid, name}
    suits: list[dict] = field(default_factory=list)            # {pid, name}
    pairs_with: list[dict] = field(default_factory=list)       # {a, b, score, reasons}
    bought: list[dict] = field(default_factory=list)           # {email, pid, times}
    bought_together: list[dict] = field(default_factory=list)  # {a, b, weight}  (a < b)

    def counts(self) -> dict:
        return {"Product": len(self.products), "Category": len(self.categories), "Color": len(self.colors),
                "Occasion": len(self.occasions), "Customer": len(self.customers),
                "IN_CATEGORY": len(self.in_category), "HAS_COLOR": len(self.has_color),
                "SUITS": len(self.suits), "PAIRS_WITH": len(self.pairs_with), "BOUGHT": len(self.bought),
                "BOUGHT_TOGETHER": len(self.bought_together)}


# ------------------------------------------------------------------ rule helpers
def _tags(p: dict) -> set[str]:
    return {t.strip().lower() for t in str(p.get("tags", "")).split(",") if t.strip()}


def _matches(p: dict, rule: dict) -> bool:
    if p["category"] in rule.get("categories", []):
        return True
    if _tags(p) & {t.lower() for t in rule.get("tags", [])}:
        return True
    name = p["name"].lower()
    return any(k.lower() in name for k in rule.get("keywords", []))


def product_styles(p: dict, rules: dict | None = None) -> list[str]:
    rules = rules or load_kg_rules()
    return sorted(s for s, rule in rules["styles"].items() if _matches(p, rule))


def product_occasions(p: dict, rules: dict | None = None) -> list[str]:
    rules = rules or load_kg_rules()
    return [o for o, rule in rules["occasions"].items() if _matches(p, rule)]


def genders_compatible(a: str, b: str) -> bool:
    if "Kids" in (a, b):
        return a == b
    return a == b or "Unisex" in (a, b)


def pair_score(a: dict, b: dict, rules: dict | None = None) -> tuple[float, list[str]] | None:
    """Score how well product b completes product a's look (None = they don't pair)."""
    rules = rules or load_kg_rules()
    if a["id"] == b["id"] or b["category"] not in rules["pairs_with"].get(a["category"], []):
        return None
    if not genders_compatible(a["gender"], b["gender"]):
        return None
    sa, sb = set(a["styles"]), set(b["styles"])
    versatile = "versatile" in sa or "versatile" in sb
    shared_styles = (sa & sb) - {"versatile"}
    if not shared_styles and not versatile:
        return None
    w = rules["scoring"]
    score = w["category_rule"]
    reasons = [f"{b['category']} completes a {a['category']} look"]
    if shared_styles:
        score += w["style_match"]
        reasons.append("same " + "/".join(sorted(shared_styles)) + " style")
    shared_occ = sorted(set(a["occasions"]) & set(b["occasions"]))
    if shared_occ:
        score += w["shared_occasion"]
        reasons.append("both suit " + ", ".join(shared_occ))
    neutral = {c.lower() for c in rules["neutral_colors"]}
    if a["color"].lower() in neutral or b["color"].lower() in neutral or a["color"] == b["color"]:
        score += w["color_harmony"]
        reasons.append(f"{b['color']} goes with {a['color']}")
    if "bestseller" in _tags(b):
        score += w["bestseller"]
        reasons.append("bestseller")
    return round(score, 2), reasons


# ------------------------------------------------------------------ build
def build_graph_data(store_path: Path | str, rules: dict | None = None) -> GraphData:
    rules = rules or load_kg_rules()
    with ExcelDB(store_path).session() as s:
        variants = s.all("Products")
        customers = s.all("Customers")
        orders = s.all("Orders")
        items = s.all("OrderItems")

    products: dict[str, dict] = {}
    for v in variants:
        if v["product_id"] in products:
            continue
        p = {"id": v["product_id"], "name": v["name"], "category": v["category"], "gender": v["gender"],
             "color": v["color"], "price": int(v["price"]), "mrp": int(v["mrp"]), "tags": sorted(_tags(v)),
             "description": v["description"]}
        p["styles"] = product_styles({**p, "tags": v["tags"]}, rules)
        p["occasions"] = product_occasions({**p, "tags": v["tags"]}, rules)
        products[p["id"]] = p

    g = GraphData(products=list(products.values()))
    g.categories = sorted({p["category"] for p in g.products})
    g.colors = sorted({p["color"] for p in g.products})
    g.occasions = list(rules["occasions"])
    for p in g.products:
        g.in_category.append({"pid": p["id"], "name": p["category"]})
        g.has_color.append({"pid": p["id"], "name": p["color"]})
        g.suits += [{"pid": p["id"], "name": o} for o in p["occasions"]]
    for a in g.products:
        for b in g.products:
            scored = pair_score(a, b, rules)
            if scored:
                g.pairs_with.append({"a": a["id"], "b": b["id"], "score": scored[0], "reasons": scored[1]})

    # Purchases: who bought what, and which products appear in the same order
    order_email = {o["order_id"]: str(o["customer_email"]).lower() for o in orders if o["status"] != "Cancelled"}
    per_order: dict[str, set[str]] = defaultdict(set)
    bought: Counter = Counter()
    for it in items:
        email = order_email.get(it["order_id"])
        if not email or it["product_id"] not in products:
            continue
        per_order[it["order_id"]].add(it["product_id"])
        bought[(email, it["product_id"])] += 1
    together: Counter = Counter()
    for pids in per_order.values():
        for a, b in combinations(sorted(pids), 2):
            together[(a, b)] += 1

    known = {str(c["email"]).lower(): c for c in customers}
    emails = sorted({e for e, _ in bought} | set(known))
    g.customers = [{"email": e, "name": known.get(e, {}).get("name", ""),
                    "customer_id": known.get(e, {}).get("customer_id", "")} for e in emails]
    g.bought = [{"email": e, "pid": pid, "times": n} for (e, pid), n in sorted(bought.items())]
    g.bought_together = [{"a": a, "b": b, "weight": n} for (a, b), n in sorted(together.items())]
    return g
