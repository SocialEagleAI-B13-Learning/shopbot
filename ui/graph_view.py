"""Turn a knowledge-graph neighbourhood (from /graph/products/{id}) into a Graphviz DOT drawing."""
from __future__ import annotations

STYLE = {  # label -> (fill colour, shape)
    "Product": ("#DCEBFB", "box"), "Category": ("#E3F4E1", "ellipse"), "Color": ("#FBE3EC", "ellipse"),
    "Occasion": ("#FDEBD3", "ellipse"), "Customer": ("#ECECEC", "ellipse"),
}
CENTER_FILL = "#F7C95C"
EDGE_STYLE = {  # relationship -> (colour, style, short label)
    "PAIRS_WITH": ("#7F56D9", "solid", "pairs with"), "BOUGHT_TOGETHER": ("#D9480F", "bold", "bought together"),
    "SUITS": ("#B7791F", "dashed", "suits"), "IN_CATEGORY": ("#2F855A", "dashed", "category"),
    "HAS_COLOR": ("#B83280", "dotted", "colour"), "BOUGHT": ("#718096", "solid", "bought"),
}
ALL_RELATIONSHIPS = list(EDGE_STYLE)


def _q(text: object) -> str:
    """Quote for DOT. Real newlines become DOT line breaks."""
    return '"' + str(text).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n") + '"'


def node_label(node: dict) -> str:
    label = node.get("label", "")
    if label == "Product":
        price = f"\n₹{int(node['price']):,}" if node.get("price") else ""
        return f"{node.get('name', node['id'])}{price}"
    if label == "Customer":
        email = str(node.get("email") or node["id"].split(":", 1)[-1])
        return "Customer " + email.split("@")[0][:1].upper() + "***"          # never show full emails
    return str(node.get("name", node["id"].split(":", 1)[-1]))


def to_dot(graph: dict, center_id: str, relationships: list[str] | None = None) -> str:
    """DOT source for st.graphviz_chart. `relationships` filters which edge types are drawn."""
    keep = set(relationships or ALL_RELATIONSHIPS)
    edges = [e for e in graph.get("edges", []) if e["type"] in keep]
    used = {center_id} | {e["source"] for e in edges} | {e["target"] for e in edges}
    nodes = [n for n in graph.get("nodes", []) if n["id"] in used]
    # Anonymous node ids (n0, n1, ...): customer emails never appear anywhere in the page source.
    ids = {n["id"]: f"n{i}" for i, n in enumerate(nodes)}
    lines = ["digraph G {", '  graph [rankdir=LR, bgcolor="transparent", pad=0.3, nodesep=0.35, ranksep=0.9];',
             '  node [style="filled,rounded", fontname="Helvetica", fontsize=11, color="#555555", penwidth=0.6];',
             '  edge [fontname="Helvetica", fontsize=9, fontcolor="#555555", arrowsize=0.6];']
    for n in nodes:
        fill, shape = STYLE.get(n.get("label", ""), ("#FFFFFF", "ellipse"))
        if n["id"] == center_id:
            fill = CENTER_FILL
        lines.append(f"  {ids[n['id']]} [label={_q(node_label(n))}, fillcolor={_q(fill)}, shape={shape}"
                     + (", penwidth=1.6" if n["id"] == center_id else "") + "];")
    for e in edges:
        if e["source"] not in ids or e["target"] not in ids:
            continue
        colour, style, short = EDGE_STYLE.get(e["type"], ("#999999", "solid", e["type"].lower()))
        extra = f" {e['score']}" if "score" in e else f" ×{e['weight']}" if "weight" in e else ""
        lines.append(f"  {ids[e['source']]} -> {ids[e['target']]} [label={_q(short + extra)}, color={_q(colour)}, "
                     f"style={style}];")
    lines.append("}")
    return "\n".join(lines)


def legend_markdown() -> str:
    return ("🟨 selected product · 🟦 product · 🟩 category · 🟪 colour · 🟧 occasion · ⬜ customer  \n"
            "Lines: **pairs with** (complete the look, score) · **bought together** (from orders, ×count) · "
            "suits (occasion) · category · colour · bought")
