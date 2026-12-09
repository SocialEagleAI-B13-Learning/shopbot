"""Product Graph - explore ShopBot's knowledge graph: how products connect to outfits, occasions and buyers."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st  # noqa: E402

from ui.api_client import APIError, ShopBotAPI  # noqa: E402
from ui.graph_view import ALL_RELATIONSHIPS, legend_markdown, to_dot  # noqa: E402

st.set_page_config(page_title="ShopBot - Product Graph", page_icon="🕸️", layout="wide")
api: ShopBotAPI = st.session_state.setdefault("api", ShopBotAPI())

st.markdown("## 🕸️ Product Knowledge Graph")
st.caption("How ShopBot knows what goes together: outfit rules, occasions, and what customers actually buy together.")

try:
    catalog = api.catalog()
except APIError as e:
    st.error(e.message)
    st.stop()

labels = {f"{p['name']} · {p['color']} ({p['product_id']})": p["product_id"] for p in catalog}
default = next((i for i, k in enumerate(labels) if labels[k] == "KI01"), 0)
c1, c2 = st.columns([2, 3])
choice = c1.selectbox("Product", list(labels), index=default)
rels = c2.multiselect("Relationships", ALL_RELATIONSHIPS, default=ALL_RELATIONSHIPS,
                      format_func=lambda r: r.replace("_", " ").lower())
pid = labels[choice]

try:
    graph = api.graph(pid)
except APIError as e:
    st.error(e.message)
    st.stop()

st.graphviz_chart(to_dot(graph, f"Product:{pid}", rels), use_container_width=True)
st.caption(legend_markdown())

look_col, info_col = st.columns(2)
with look_col:
    st.markdown("#### ✨ Complete the look")
    try:
        look = api.complete_the_look(pid)
        if not look["suggestions"]:
            st.caption("No matching items in stock right now.")
        for s in look["suggestions"]:
            st.markdown(f"**{s['name']}** · ₹{s['price']:,}  \n<small>{s['why']}</small>", unsafe_allow_html=True)
    except APIError as e:
        st.caption(e.message)
with info_col:
    st.markdown("#### 📊 Connections")
    counts: dict[str, int] = {}
    for e in graph["edges"]:
        counts[e["type"]] = counts.get(e["type"], 0) + 1
    for rel, n in sorted(counts.items(), key=lambda x: -x[1]):
        st.markdown(f"- {rel.replace('_', ' ').lower()}: **{n}**")
