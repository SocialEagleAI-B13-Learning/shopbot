"""Build (or rebuild) the ShopBot knowledge graph and show what it can do.

    python scripts/build_graph.py                   # Neo4j if NEO4J_URI works, else in-memory
    python scripts/build_graph.py --backend neo4j   # insist on Neo4j (error if unreachable)
    python scripts/build_graph.py --backend memory  # in-memory only

Re-run after re-seeding the store or editing config/knowledge_graph.yaml.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # noqa: BLE001
    pass

from app.config import settings  # noqa: E402
from app.knowledge_graph import make_backend, open_graph  # noqa: E402
from app.store import Store  # noqa: E402

BROWSER_QUERIES = """
Try these in Neo4j Browser (http://localhost:7474 for Neo4j Desktop, or Aura's Query tab):

  // 1. Complete the look for the Anarkali kurti
  MATCH (k:ShopBot:Product {id:'KI01'})-[e:PAIRS_WITH]->(p) RETURN k, e, p

  // 2. Everything around one product (category, colour, occasions, buyers, pairings)
  MATCH (k:ShopBot:Product {id:'KI01'})-[r]-(n) RETURN k, r, n

  // 3. Wedding wardrobe
  MATCH (p:ShopBot:Product)-[:SUITS]->(o:Occasion {name:'Wedding'}) RETURN p, o

  // 4. Who bought what together
  MATCH (c:ShopBot:Customer)-[b:BOUGHT]->(p:Product) RETURN c, b, p
  MATCH (a:ShopBot:Product)-[t:BOUGHT_TOGETHER]-(b) RETURN a, t, b

  // 5. Whole graph overview
  MATCH (n:ShopBot)-[r]->(m) RETURN n, r, m LIMIT 300
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["auto", "neo4j", "memory"], default=None)
    args = ap.parse_args()

    if not settings.store_excel_path.exists():
        print("store.xlsx not found. Run first:  python scripts/seed_store.py")
        raise SystemExit(1)
    try:
        backend = make_backend(args.backend)
    except RuntimeError as exc:
        print(f"ERROR: {exc}")
        print("Check NEO4J_URI / NEO4J_USERNAME / NEO4J_PASSWORD in .env and that the database is running.")
        raise SystemExit(1)

    kg = open_graph(Store(), backend=backend, rebuild=True)
    where = f"Neo4j at {settings.neo4j_uri}" if kg.backend_name == "neo4j" else "memory (Neo4j not configured/reachable)"
    print(f"Knowledge graph built in {where}")
    counts = kg.stats()["counts"]
    nodes = {k: v for k, v in counts.items() if k[0].isupper() and not k.isupper()}
    rels = {k: v for k, v in counts.items() if k.isupper()}
    print("  Nodes:         " + ", ".join(f"{k} {v}" for k, v in nodes.items()))
    print("  Relationships: " + ", ".join(f"{k} {v}" for k, v in rels.items()))

    print("\nWhat it can answer:")
    print("  - " + kg.complete_the_look("KI01")["message"])
    print("  - " + kg.customers_also_bought("KI01")["message"])
    print("  - " + kg.shop_by_occasion("cousin's wedding", "women", 8000)["message"])
    print("  - " + kg.shop_by_occasion("Diwali", "men", 5000)["message"])
    print("  - " + kg.shop_by_occasion("birthday party", "women", 4000)["message"])
    print("  - Priya (verified): " + kg.recommend_for_me("priya@example.com", "9840012345")["message"])
    if kg.backend_name == "neo4j":
        print(BROWSER_QUERIES)
    kg.backend.close()


if __name__ == "__main__":
    main()
