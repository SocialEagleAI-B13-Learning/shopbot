"""ShopBot web app (Streamlit) - entry point with page navigation.

    python scripts/run_ui.py            # http://localhost:8601
    streamlit run ui/app.py --server.port 8601

Pages: 💬 Chat (customers) · 🛟 Support Console (team, needs ADMIN_API_KEY) · 🕸️ Product Graph · 📊 Evaluation
All pages talk to the ShopBot API on port 8100.
"""
from __future__ import annotations

from pathlib import Path

import streamlit as st

HERE = Path(__file__).resolve().parent
st.set_page_config(page_title="ShopBot - Fashion Assistant", page_icon="🛍️", layout="wide")

nav = st.navigation([
    st.Page(str(HERE / "chat.py"), title="Chat", icon="💬", default=True),
    st.Page(str(HERE / "pages" / "1_Support_Console.py"), title="Support Console", icon="🛟"),
    st.Page(str(HERE / "pages" / "2_Product_Graph.py"), title="Product Graph", icon="🕸️"),
    st.Page(str(HERE / "pages" / "3_Evaluation.py"), title="Evaluation", icon="📊"),
])
nav.run()
