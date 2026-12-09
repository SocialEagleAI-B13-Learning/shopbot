"""Graph storage backends with ONE interface:

  Neo4jGraph   - the real graph database (Cypher). Used when NEO4J_URI is reachable.
  MemoryGraph  - the same graph in memory (NetworkX). Automatic fallback, and used by tests.

Both answer the same small set of questions; all recommendation logic lives in service.py,
so results are identical whichever backend is used.
"""
from __future__ import annotations

import re
from typing import Any, Protocol

import networkx as nx

from app.knowledge_graph.builder import GraphData


class GraphBackend(Protocol):
    name: str

    def load(self, data: GraphData) -> dict: ...
    def product(self, pid: str) -> dict | None: ...
    def pairs(self, pid: str) -> list[dict]: ...                 # [{id, score, reasons}]
    def bought_together(self, pid: str) -> list[dict]: ...       # [{id, weight}]
    def occasion_products(self, occasion: str) -> list[str]: ...
    def customer_products(self, email: str) -> list[str]: ...
    def add_order(self, email: str, name: str, pids: list[str]) -> None: ...
    def neighborhood(self, pid: str) -> dict: ...                # {nodes, edges} for visualisation
    def stats(self) -> dict: ...
    def close(self) -> None: ...


def _ordered_pairs(pids: list[str]) -> list[dict]:
    uniq = sorted(set(pids))
    return [{"a": a, "b": b} for i, a in enumerate(uniq) for b in uniq[i + 1:]]


# =============================================================================== memory
class MemoryGraph:
    name = "memory"

    def __init__(self) -> None:
        self.g = nx.MultiDiGraph()

    @staticmethod
    def _k(label: str, key: str) -> str:
        return f"{label}:{key}"

    def load(self, data: GraphData) -> dict:
        g = nx.MultiDiGraph()
        for p in data.products:
            g.add_node(self._k("Product", p["id"]), label="Product", **p)
        for label, names in (("Category", data.categories), ("Color", data.colors), ("Occasion", data.occasions)):
            for n in names:
                g.add_node(self._k(label, n), label=label, name=n)
        for c in data.customers:
            g.add_node(self._k("Customer", c["email"]), label="Customer", **c)
        for rel, label, rows in (("IN_CATEGORY", "Category", data.in_category),
                                 ("HAS_COLOR", "Color", data.has_color), ("SUITS", "Occasion", data.suits)):
            for r in rows:
                g.add_edge(self._k("Product", r["pid"]), self._k(label, r["name"]), key=rel, type=rel)
        for r in data.pairs_with:
            g.add_edge(self._k("Product", r["a"]), self._k("Product", r["b"]), key="PAIRS_WITH",
                       type="PAIRS_WITH", score=r["score"], reasons=r["reasons"])
        for r in data.bought:
            g.add_edge(self._k("Customer", r["email"]), self._k("Product", r["pid"]), key="BOUGHT",
                       type="BOUGHT", times=r["times"])
        for r in data.bought_together:
            g.add_edge(self._k("Product", r["a"]), self._k("Product", r["b"]), key="BOUGHT_TOGETHER",
                       type="BOUGHT_TOGETHER", weight=r["weight"])
        self.g = g
        return self.stats()

    def product(self, pid: str) -> dict | None:
        node = self.g.nodes.get(self._k("Product", str(pid).upper()))
        return {k: v for k, v in node.items() if k != "label"} if node else None

    def pairs(self, pid: str) -> list[dict]:
        src = self._k("Product", str(pid).upper())
        if src not in self.g:
            return []
        out = [{"id": self.g.nodes[b]["id"], "score": d["score"], "reasons": list(d["reasons"])}
               for _, b, k, d in self.g.out_edges(src, keys=True, data=True) if k == "PAIRS_WITH"]
        return sorted(out, key=lambda r: (-r["score"], r["id"]))

    def bought_together(self, pid: str) -> list[dict]:
        node = self._k("Product", str(pid).upper())
        if node not in self.g:
            return []
        out = [{"id": self.g.nodes[b]["id"], "weight": d["weight"]}
               for _, b, k, d in self.g.out_edges(node, keys=True, data=True) if k == "BOUGHT_TOGETHER"]
        out += [{"id": self.g.nodes[a]["id"], "weight": d["weight"]}
                for a, _, k, d in self.g.in_edges(node, keys=True, data=True) if k == "BOUGHT_TOGETHER"]
        return sorted(out, key=lambda r: (-r["weight"], r["id"]))

    def occasion_products(self, occasion: str) -> list[str]:
        node = self._k("Occasion", occasion)
        if node not in self.g:
            return []
        return sorted(self.g.nodes[a]["id"] for a, _, k in self.g.in_edges(node, keys=True) if k == "SUITS")

    def customer_products(self, email: str) -> list[str]:
        node = self._k("Customer", str(email).lower())
        if node not in self.g:
            return []
        return sorted(self.g.nodes[b]["id"] for _, b, k in self.g.out_edges(node, keys=True) if k == "BOUGHT")

    def add_order(self, email: str, name: str, pids: list[str]) -> None:
        email = str(email).lower()
        c = self._k("Customer", email)
        if c not in self.g:
            self.g.add_node(c, label="Customer", email=email, name=name, customer_id="")
        for pid in set(pids):
            p = self._k("Product", pid)
            if p not in self.g:
                continue
            if self.g.has_edge(c, p, key="BOUGHT"):
                self.g.edges[c, p, "BOUGHT"]["times"] += 1
            else:
                self.g.add_edge(c, p, key="BOUGHT", type="BOUGHT", times=1)
        for r in _ordered_pairs([p for p in pids if self._k("Product", p) in self.g]):
            a, b = self._k("Product", r["a"]), self._k("Product", r["b"])
            if self.g.has_edge(a, b, key="BOUGHT_TOGETHER"):
                self.g.edges[a, b, "BOUGHT_TOGETHER"]["weight"] += 1
            else:
                self.g.add_edge(a, b, key="BOUGHT_TOGETHER", type="BOUGHT_TOGETHER", weight=1)

    def neighborhood(self, pid: str) -> dict:
        center = self._k("Product", str(pid).upper())
        if center not in self.g:
            return {"nodes": [], "edges": []}
        nodes = {center}
        edges = []
        for u, v, k, d in list(self.g.out_edges(center, keys=True, data=True)) + \
                list(self.g.in_edges(center, keys=True, data=True)):
            nodes |= {u, v}
            edges.append({"source": u, "target": v, "type": k,
                          **{x: y for x, y in d.items() if x in ("score", "weight", "times")}})
        return {"nodes": [{"id": n, **{k: v for k, v in self.g.nodes[n].items()
                                       if k in ("label", "name", "price", "category", "email")}}
                          for n in sorted(nodes)], "edges": edges}

    def stats(self) -> dict:
        counts: dict[str, int] = {}
        for _, d in self.g.nodes(data=True):
            counts[d["label"]] = counts.get(d["label"], 0) + 1
        for _, _, k in self.g.edges(keys=True):
            counts[k] = counts.get(k, 0) + 1
        return counts

    def close(self) -> None:
        pass


# =============================================================================== neo4j
LABEL_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,40}$")
NODE_KEYS = {"Product": "id", "Customer": "email", "Category": "name", "Color": "name", "Occasion": "name"}


class Neo4jGraph:
    """All ShopBot nodes carry an extra namespace label (default :ShopBot), so the graph can live
    in a database that has other data - and clearing it never touches anything else."""
    name = "neo4j"

    def __init__(self, uri: str, user: str, password: str, database: str | None = None,
                 namespace: str = "ShopBot", connect_timeout: float = 5.0):
        from neo4j import GraphDatabase
        if not LABEL_RE.match(namespace):
            raise ValueError(f"Invalid namespace label {namespace!r}")
        self.ns = namespace
        self.database = database or None
        self.driver = GraphDatabase.driver(uri, auth=(user, password), connection_timeout=connect_timeout)

    # -------------------------------------------------------------- helpers
    def ping(self) -> None:
        self.driver.verify_connectivity()

    def _q(self, cypher: str, **params: Any) -> list[dict]:
        records, _, _ = self.driver.execute_query(cypher.replace("{NS}", self.ns), params,
                                                  database_=self.database)
        return [r.data() for r in records]

    def _batches(self, cypher: str, rows: list[dict], size: int = 500) -> None:
        for i in range(0, len(rows), size):
            self._q(cypher, rows=rows[i:i + size])

    # -------------------------------------------------------------- load
    def clear(self) -> None:
        self._q("MATCH (n:{NS}) DETACH DELETE n")

    def _constraints(self) -> None:
        for label, prop in (("Product", "id"), ("Category", "name"), ("Color", "name"),
                            ("Occasion", "name"), ("Customer", "email")):
            name = f"{self.ns.lower()}_{label.lower()}_{prop}"
            try:
                self._q(f"CREATE CONSTRAINT {name} IF NOT EXISTS FOR (n:{label}) REQUIRE n.{prop} IS UNIQUE")
            except Exception:  # noqa: BLE001 - e.g. other data already breaks uniqueness; MERGE still works
                pass

    def load(self, data: GraphData) -> dict:
        self.clear()
        self._constraints()
        products = [{k: v for k, v in p.items()} for p in data.products]
        self._batches("UNWIND $rows AS r MERGE (p:{NS}:Product {id: r.id}) SET p += r", products)
        for label, names in (("Category", data.categories), ("Color", data.colors), ("Occasion", data.occasions)):
            self._batches(f"UNWIND $rows AS r MERGE (:{{NS}}:{label} {{name: r.name}})", [{"name": n} for n in names])
        self._batches("UNWIND $rows AS r MERGE (c:{NS}:Customer {email: r.email}) "
                      "SET c.name = r.name, c.customer_id = r.customer_id", data.customers)
        for rel, label, rows in (("IN_CATEGORY", "Category", data.in_category),
                                 ("HAS_COLOR", "Color", data.has_color), ("SUITS", "Occasion", data.suits)):
            self._batches(f"UNWIND $rows AS r MATCH (p:{{NS}}:Product {{id: r.pid}}) "
                          f"MATCH (x:{{NS}}:{label} {{name: r.name}}) MERGE (p)-[:{rel}]->(x)", rows)
        self._batches("UNWIND $rows AS r MATCH (a:{NS}:Product {id: r.a}) MATCH (b:{NS}:Product {id: r.b}) "
                      "MERGE (a)-[e:PAIRS_WITH]->(b) SET e.score = r.score, e.reasons = r.reasons",
                      data.pairs_with)
        self._batches("UNWIND $rows AS r MATCH (c:{NS}:Customer {email: r.email}) "
                      "MATCH (p:{NS}:Product {id: r.pid}) MERGE (c)-[e:BOUGHT]->(p) SET e.times = r.times",
                      data.bought)
        self._batches("UNWIND $rows AS r MATCH (a:{NS}:Product {id: r.a}) MATCH (b:{NS}:Product {id: r.b}) "
                      "MERGE (a)-[e:BOUGHT_TOGETHER]->(b) SET e.weight = r.weight", data.bought_together)
        return self.stats()

    # -------------------------------------------------------------- queries
    def product(self, pid: str) -> dict | None:
        rows = self._q("MATCH (p:{NS}:Product {id: $id}) RETURN properties(p) AS p", id=str(pid).upper())
        return rows[0]["p"] if rows else None

    def pairs(self, pid: str) -> list[dict]:
        return self._q("MATCH (:{NS}:Product {id: $id})-[e:PAIRS_WITH]->(b:{NS}:Product) "
                       "RETURN b.id AS id, e.score AS score, e.reasons AS reasons ORDER BY score DESC, id",
                       id=str(pid).upper())

    def bought_together(self, pid: str) -> list[dict]:
        return self._q("MATCH (:{NS}:Product {id: $id})-[e:BOUGHT_TOGETHER]-(b:{NS}:Product) "
                       "RETURN b.id AS id, e.weight AS weight ORDER BY weight DESC, id", id=str(pid).upper())

    def occasion_products(self, occasion: str) -> list[str]:
        rows = self._q("MATCH (p:{NS}:Product)-[:SUITS]->(:{NS}:Occasion {name: $occ}) "
                       "RETURN p.id AS id ORDER BY id", occ=occasion)
        return [r["id"] for r in rows]

    def customer_products(self, email: str) -> list[str]:
        rows = self._q("MATCH (:{NS}:Customer {email: $email})-[:BOUGHT]->(p:{NS}:Product) "
                       "RETURN p.id AS id ORDER BY id", email=str(email).lower())
        return [r["id"] for r in rows]

    def add_order(self, email: str, name: str, pids: list[str]) -> None:
        email = str(email).lower()
        self._q("MERGE (c:{NS}:Customer {email: $email}) ON CREATE SET c.name = $name, c.customer_id = '' "
                "WITH c UNWIND $pids AS pid MATCH (p:{NS}:Product {id: pid}) "
                "MERGE (c)-[e:BOUGHT]->(p) ON CREATE SET e.times = 1 ON MATCH SET e.times = e.times + 1",
                email=email, name=name, pids=sorted(set(pids)))
        pairs = _ordered_pairs(pids)
        if pairs:
            self._q("UNWIND $rows AS r MATCH (a:{NS}:Product {id: r.a}) MATCH (b:{NS}:Product {id: r.b}) "
                    "MERGE (a)-[e:BOUGHT_TOGETHER]->(b) ON CREATE SET e.weight = 1 "
                    "ON MATCH SET e.weight = e.weight + 1", rows=pairs)

    def neighborhood(self, pid: str) -> dict:
        rows = self._q(
            "MATCH (p:{NS}:Product {id: $id}) OPTIONAL MATCH (p)-[r]-(m:{NS}) "
            "RETURN properties(p) AS p, collect(CASE WHEN r IS NULL THEN NULL ELSE "
            "{type: type(r), outgoing: startNode(r) = p, props: properties(r), node: properties(m), "
            "labels: labels(m)} END) AS rels", id=str(pid).upper())
        if not rows:
            return {"nodes": [], "edges": []}
        center = f"Product:{rows[0]['p']['id']}"
        nodes = {center: {"id": center, "label": "Product", "name": rows[0]["p"]["name"],
                          "price": rows[0]["p"].get("price"), "category": rows[0]["p"].get("category")}}
        edges = []
        for r in rows[0]["rels"]:
            label = next(l for l in r["labels"] if l != self.ns)
            key = r["node"][NODE_KEYS[label]]
            nid = f"{label}:{key}"
            nodes[nid] = {"id": nid, "label": label,
                          **{k: v for k, v in r["node"].items() if k in ("name", "price", "category", "email")}}
            src, dst = (center, nid) if r["outgoing"] else (nid, center)
            edges.append({"source": src, "target": dst, "type": r["type"],
                          **{k: v for k, v in r["props"].items() if k in ("score", "weight", "times")}})
        return {"nodes": [nodes[k] for k in sorted(nodes)], "edges": edges}

    def stats(self) -> dict:
        counts: dict[str, int] = {}
        for r in self._q("MATCH (n:{NS}) UNWIND labels(n) AS l WITH l WHERE l <> $ns "
                         "RETURN l AS label, count(*) AS n", ns=self.ns):
            counts[r["label"]] = r["n"]
        for r in self._q("MATCH (:{NS})-[e]->(:{NS}) RETURN type(e) AS type, count(*) AS n"):
            counts[r["type"]] = r["n"]
        return counts

    def close(self) -> None:
        self.driver.close()
