"""Support Console - for ShopBot's human support team (needs the ADMIN_API_KEY).

Tabs: 💬 Live chats (join, reply to customers in real time, end chat) · 🎫 Tickets (status, notes).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st  # noqa: E402

from ui.api_client import APIError, ShopBotAPI  # noqa: E402
from ui.format import md  # noqa: E402

st.set_page_config(page_title="ShopBot - Support Console", page_icon="🛟", layout="wide")

api: ShopBotAPI = st.session_state.setdefault("api", ShopBotAPI())
ss = st.session_state
STATUSES = ["Open", "In Progress", "Waiting on Customer", "Resolved", "Closed"]
PRIORITY_ICON = {"Urgent": "🔴", "High": "🟠", "Normal": "🟢", "Low": "⚪"}
CHANNEL_LABEL = {"n8n": "n8n → email + Slack", "email": "📧 Email", "slack": "💬 Slack"}


def env_key() -> str:
    key = os.getenv("ADMIN_API_KEY", "")
    if not key:
        try:
            from app.config import settings
            key = settings.admin_api_key
        except Exception:  # noqa: BLE001
            key = ""
    return key


def alert_summary(notified: dict) -> str:
    if not notified:
        return "Alerts: not sent yet"
    if notified.get("status") == "sending":
        return "Alerts: sending…"
    parts = []
    for ch in ("n8n", "email", "slack"):
        v = notified.get(ch)
        if v is None:
            continue
        icon = "✅" if v == "sent" else "➖" if v == "not_configured" else "❌"
        parts.append(f"{icon} {CHANNEL_LABEL[ch]}")
    return "Alerts: " + " · ".join(parts)


st.markdown("## 🛟 Support Console")
ss.setdefault("admin_key", env_key())
ss.setdefault("agent_name", "Support Team")

if not ss.admin_key:
    with st.form("login"):
        key = st.text_input("Admin key", type="password", help="The ADMIN_API_KEY from .env")
        if st.form_submit_button("Open console"):
            ss.admin_key = key
            st.rerun()
    st.stop()

try:
    stats = api.stats(ss.admin_key)
except APIError as e:
    if e.status in (401, 503):
        st.error("Wrong or missing admin key." if e.status == 401 else e.message)
        if st.button("Try another key"):
            ss.admin_key = ""
            st.rerun()
    else:
        st.error(e.message)
    st.stop()

# ---------------------------------------------------------------- overview
live = stats.get("live_chats", {"waiting": 0, "connected": 0})
c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("Waiting for agent", live["waiting"])
c2.metric("Live now", live["connected"])
c3.metric("Open tickets", stats["tickets"]["open"])
c4.metric("Escalations", stats["tickets"]["escalations"])
c5.metric("Guardrail events", sum(stats["guardrails"].values()))
c6.metric("Active chats", stats["active_sessions"])
ss.agent_name = st.text_input("Your name (shown to customers)", value=ss.agent_name, max_chars=60)

chats_tab, tickets_tab = st.tabs([f"💬 Live chats ({live['waiting'] + live['connected']})", "🎫 Tickets"])


# ================================================================ live chats
@st.fragment(run_every=3)
def live_chat_panel() -> None:
    try:
        chats = api.live_chats(ss.admin_key)
    except APIError as e:
        st.error(e.message)
        return
    if not chats:
        st.info("No customers are waiting. When someone asks for a person, they appear here instantly "
                "(and you get an email + Slack alert).")
        return
    ids = [c["session_id"] for c in chats]
    if ss.get("open_chat") not in ids:
        ss.open_chat = ids[0]
    left, right = st.columns([2, 3], gap="large")
    with left:
        for c in chats:
            icon = "🟡 waiting" if c["status"] == "waiting" else f"🟢 with {c['agent_name']}"
            with st.container(border=True):
                st.markdown(f"**{PRIORITY_ICON.get(c['priority'], '')} {c['ticket_id']}** · {icon} · "
                            f"{c['waiting_s'] // 60} min  \n{c['customer_name'] or 'Customer'} · order "
                            f"{c['order_id'] or '-'}")
                st.caption((c["issue"] or "")[:140])
                st.button("Open", key=f"open_{c['session_id']}", on_click=lambda sid=c["session_id"]:
                          ss.__setitem__("open_chat", sid), use_container_width=True)
    with right:
        chat = next(c for c in chats if c["session_id"] == ss.open_chat)
        st.markdown(f"#### {chat['ticket_id']} · {chat['customer_name'] or 'Customer'}")
        st.caption(alert_summary(chat.get("notified") or {}))
        thread = st.container(height=380, border=True)
        with thread:
            for m in chat["messages"]:
                if m["speaker"] == "system":
                    st.caption(f"{m['ts']} · {m['text']}")
                    continue
                who = "user" if m["speaker"] == "customer" else "assistant"
                with st.chat_message(who, avatar="🧑" if who == "user" else "🧑‍💼"):
                    st.markdown(md(m["text"]))
                    st.caption(m["ts"])
        if chat["status"] == "waiting":
            if st.button(f"🙋 Join as {ss.agent_name}", type="primary", use_container_width=True):
                api.join_chat(ss.admin_key, chat["session_id"], ss.agent_name)
                st.rerun()
        with st.form(f"reply_{chat['session_id']}", clear_on_submit=True):
            text = st.text_area("Reply to the customer", height=80, placeholder="Type your message…")
            if st.form_submit_button("Send ➤", type="primary") and text.strip():
                api.send_to_customer(ss.admin_key, chat["session_id"], text, ss.agent_name)
                st.rerun()
        with st.expander("✅ End chat"):
            resolve = st.checkbox("Mark the ticket as resolved", value=True, key=f"resolve_{chat['session_id']}")
            note = st.text_input("Resolution note", key=f"note_{chat['session_id']}",
                                 placeholder="e.g. Free replacement arranged")
            if st.button("End chat and hand back to ShopBot", key=f"end_{chat['session_id']}"):
                api.end_chat(ss.admin_key, chat["session_id"], resolve, note or None)
                ss.open_chat = None
                st.rerun()
        if st.button("📣 Resend email + Slack alert", key=f"resend_{chat['session_id']}"):
            result = api.resend_alert(ss.admin_key, chat["ticket_id"])
            st.toast(alert_summary(result))


with chats_tab:
    live_chat_panel()


# ================================================================ tickets
with tickets_tab:
    left, right = st.columns([3, 2], gap="large")
    with left:
        f1, f2 = st.columns([2, 1])
        status_filter = f1.selectbox("Show", ["Open + In Progress", "All"] + STATUSES, key="status_filter")
        f2.button("🔄 Refresh", use_container_width=True)
        tickets = api.tickets(ss.admin_key)
        if status_filter == "Open + In Progress":
            tickets = [t for t in tickets if t["status"] in {"Open", "In Progress"}]
        elif status_filter != "All":
            tickets = [t for t in tickets if t["status"] == status_filter]
        if not tickets:
            st.info("No tickets here. 🎉")
        else:
            rows = [{"Ticket": t["ticket_id"], "Priority": f"{PRIORITY_ICON.get(t['priority'], '')} {t['priority']}",
                     "Status": t["status"], "Customer": t["customer_name"] or t["customer_email"] or "-",
                     "Order": t["order_id"] or "-", "Category": t["category"], "Channel": t["channel"],
                     "Assigned": t["assigned_to"] or "-", "Created": t["created_at"]} for t in tickets]
            st.dataframe(rows, hide_index=True, use_container_width=True)

    with right:
        if tickets:
            chosen = st.selectbox("Open ticket", [t["ticket_id"] for t in tickets], key="chosen_ticket")
            t = api.ticket(ss.admin_key, chosen)
            st.markdown(f"### {PRIORITY_ICON.get(t['priority'], '')} {t['ticket_id']} · {t['status']}")
            st.markdown(f"**Customer:** {t['customer_name'] or '-'} · {t['customer_email'] or '-'}  \n"
                        f"**Order:** {t['order_id'] or '-'} · **Channel:** {t['channel']} · **Created:** {t['created_at']}")
            st.info(t["message"])
            if t.get("handoff"):
                st.caption(f"💬 Live chat: {t['handoff']['status']} · {alert_summary(t['handoff'].get('notified') or {})}")

            with st.expander("💬 Conversation", expanded=True):
                if not t.get("history"):
                    st.caption("No chat history (the chat may have ended or the API restarted).")
                for h in t.get("history", []):
                    avatar = {"Customer": "🧑", "ShopBot": "🤖", "Support": "🧑‍💼"}[h["speaker"]]
                    with st.chat_message("user" if h["speaker"] == "Customer" else "assistant", avatar=avatar):
                        st.markdown(md(h["text"]))

            with st.form("update"):
                assigned = st.text_input("Assigned to", value=t["assigned_to"] or ss.agent_name)
                new_status = st.selectbox("Status", STATUSES,
                                          index=STATUSES.index(t["status"]) if t["status"] in STATUSES else 0)
                resolution = st.text_area("Resolution / notes", value=t["resolution"] or "", height=90)
                if st.form_submit_button("💾 Save", type="primary"):
                    try:
                        api.update_ticket(ss.admin_key, t["ticket_id"], status=new_status, assigned_to=assigned,
                                          resolution=resolution)
                        st.toast(f"{t['ticket_id']} updated ✅")
                        st.rerun()
                    except APIError as e:
                        st.error(e.message)
