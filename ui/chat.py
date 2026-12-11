"""ShopBot - customer chat page (opened through ui/app.py)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st  # noqa: E402

from ui.api_client import APIError, ShopBotAPI  # noqa: E402
from ui.format import md  # noqa: E402

st.set_page_config(page_title="ShopBot - Fashion Assistant", page_icon="🛍️", layout="wide")

AGENT_ICON = {"manager": "🤖", "order-agent": "🛍️", "support-agent": "🛟", "guardrail": "🛡️",
              "human": "🧑‍💼", "human-queue": "🙋"}
AGENT_NAME = {"manager": "ShopBot", "order-agent": "Order assistant", "support-agent": "Support assistant",
              "guardrail": "Safety check", "human": "Support team", "human-queue": "Support queue"}
LANG_NAME = {"en": "English", "ta": "தமிழ்", "hi": "हिन्दी"}
EXAMPLES = ["Show me kurtis under ₹1500", "Outfit for my cousin's wedding under 8000",
            "Where is my order SB10002? priya@example.com", "How long do refunds take?",
            "எனக்கு சேலை வேணும்", "मुझे काली टी-शर्ट चाहिए", "I want to talk to a person"]
LANG_CHOICES = {"auto": "🌐 Auto", "en": "English", "ta": "தமிழ்", "hi": "हिन्दी"}
UI = {
    "auto": {"try": "💡 Try asking", "new": "🆕 New chat", "placeholder": "Type your message… (English, தமிழ், हिन्दी)",
             "welcome": "**Vanakkam! Namaste! Hello!** 👋  Ask me to find clothes, put together an outfit, place or "
                        "track an order, or answer questions about delivery, returns and payments - in English, "
                        "தமிழ் or हिन्दी.", "examples": EXAMPLES},
    "en": {"try": "💡 Try asking", "new": "🆕 New chat", "placeholder": "Type your message…",
           "welcome": "**Hello!** 👋  Ask me to find clothes, put together an outfit, place or track an order, or "
                      "answer questions about delivery, returns and payments.", "examples": EXAMPLES[:4] + EXAMPLES[6:]},
    "ta": {"try": "💡 இப்படி கேளுங்கள்", "new": "🆕 புதிய உரையாடல்", "placeholder": "உங்கள் செய்தியை டைப் செய்யுங்கள்…",
           "welcome": "**வணக்கம்!** 👋  உடைகளைத் தேட, அவுட்ஃபிட் தேர்வு செய்ய, ஆர்டர் செய்ய அல்லது டிராக் செய்ய, "
                      "டெலிவரி, ரிட்டர்ன், பேமெண்ட் பற்றிய கேள்விகளுக்கு என்னிடம் கேளுங்கள்.",
           "examples": ["₹1500க்குள் குர்தி காட்டுங்கள்", "கல்யாணத்துக்கு சிவப்பு பட்டுப் புடவை", "என் ஆர்டர் SB10002 எங்க இருக்கு?",
                        "ரீஃபண்ட் எத்தனை நாள் ஆகும்?", "enakku karuppu tshirt venum", "மனிதரிடம் பேச வேண்டும்"]},
    "hi": {"try": "💡 ऐसे पूछें", "new": "🆕 नई चैट", "placeholder": "अपना संदेश लिखें…",
           "welcome": "**नमस्ते!** 👋  कपड़े ढूँढने, आउटफिट चुनने, ऑर्डर करने या ट्रैक करने, और डिलीवरी, रिटर्न और "
                      "पेमेंट से जुड़े सवालों के लिए मुझसे पूछें।",
           "examples": ["₹1500 से कम की कुर्ती दिखाओ", "शादी के लिए लाल साड़ी", "मेरा ऑर्डर SB10002 कहाँ है?",
                        "रिफंड में कितने दिन लगते हैं?", "mujhe kaali tshirt chahiye", "मुझे किसी इंसान से बात करनी है"]},
}

api: ShopBotAPI = st.session_state.setdefault("api", ShopBotAPI())
ss = st.session_state
ss.setdefault("session_id", None)
ss.setdefault("messages", [])          # [{"role": "user"|"assistant", "text": str, "meta": dict}]
ss.setdefault("queued", None)          # message queued by a button click
ss.setdefault("lang", "auto")          # reply language picked in the sidebar
ss.setdefault("handoff", None)         # live chat with a person: {"next", "status", "ticket", "agent"}


# ============================================================================ actions
def send(text: str) -> None:
    ss.queued = text


def new_chat() -> None:
    if ss.session_id:
        try:
            api.reset(ss.session_id)
        except APIError:
            pass
    ss.session_id, ss.messages, ss.queued, ss.handoff = None, [], None, None


def record_feedback(index: int) -> None:
    value = ss.get(f"fb_{index}")
    meta = ss.messages[index]["meta"]
    if value is None or not meta.get("run_id"):
        return
    try:
        api.feedback(meta["run_id"], good=bool(value))
        st.toast("Thanks for the feedback! 🙏")
    except APIError as e:
        st.toast(f"Could not send feedback: {e.message}")


def confirm(approved: bool) -> None:
    try:
        reply = api.confirm(ss.session_id, approved)
        ss.messages.append({"role": "user", "text": "✅ Confirm" if approved else "❌ Cancel", "meta": {}})
        track_handoff(reply.get("handoff"))
        if reply["reply"].strip():
            ss.messages.append({"role": "assistant", "text": reply["reply"], "meta": reply})
    except APIError as e:
        st.error(e.message)


# ============================================================================ rendering
def render_meta(meta: dict, index: int) -> None:
    name = AGENT_NAME.get(meta.get("agent"), "ShopBot")
    if meta.get("agent_name"):
        name = f"{name} · {meta['agent_name']}"
    bits = [f"{AGENT_ICON.get(meta.get('agent'), '🤖')} {name}"]
    if meta.get("language"):
        bits.append(LANG_NAME.get(meta["language"], meta["language"]))
    if meta.get("elapsed_ms"):
        bits.append(f"{meta['elapsed_ms'] / 1000:.1f}s")
    st.caption(" · ".join(bits))
    if meta.get("sources"):
        st.caption("📚 " + "  |  ".join(meta["sources"][:2]))
    shown = [f for f in meta.get("flags", []) if f not in {"truncated"}]
    if shown:
        st.caption("🛡️ " + ", ".join(f.replace("_", " ") for f in shown))
    if meta.get("run_id") and meta.get("agent") not in {"guardrail", "human", "human-queue"}:
        st.feedback("thumbs", key=f"fb_{index}", on_change=record_feedback, args=(index,))


def render_confirmation(meta: dict) -> None:
    conf = meta.get("confirmation") or {}
    with st.container(border=True):
        for action in conf.get("actions", []):
            st.markdown(f"**{action.get('title', 'Please confirm')}**")
            for item in action.get("items", []):
                st.markdown(f"- {item}")
            for detail in action.get("details", []):
                st.caption(detail)
        c1, c2, _ = st.columns([1, 1, 3])
        c1.button("✅ Confirm", type="primary", on_click=confirm, args=(True,), key="confirm_yes",
                  use_container_width=True)
        c2.button("❌ Cancel", on_click=confirm, args=(False,), key="confirm_no", use_container_width=True)


def render_messages() -> None:
    last = len(ss.messages) - 1
    for i, m in enumerate(ss.messages):
        if not m["text"].strip():
            continue
        if m["role"] == "user":
            with st.chat_message("user", avatar="🧑"):
                st.markdown(m["text"])
            continue
        meta = m["meta"]
        with st.chat_message("assistant", avatar=AGENT_ICON.get(meta.get("agent"), "🤖")):
            if meta.get("needs_confirmation") and i == last:
                lead = m["text"].split("\n\n" + (meta.get("confirmation") or {}).get("summary", "@@"))[0]
                if lead.strip() and lead.strip() != m["text"].strip():
                    st.markdown(md(lead))
                render_confirmation(meta)
            else:
                st.markdown(md(m["text"]))
            render_meta(meta, i)
            if i == last and meta.get("options") and not meta.get("needs_confirmation"):
                cols = st.columns(len(meta["options"]))
                for col, opt in zip(cols, meta["options"]):
                    col.button(opt["label"], key=f"opt_{i}_{opt['value']}", on_click=send, args=(opt["value"],),
                               use_container_width=True)


def ask(text: str) -> None:
    ss.messages.append({"role": "user", "text": text, "meta": {}})
    with st.chat_message("user", avatar="🧑"):
        st.markdown(text)
    with st.chat_message("assistant", avatar="🤖"):
        with st.status("ShopBot is on it…", expanded=False) as status:
            reply = None
            try:
                for event in api.chat_stream(text, ss.session_id, ss.lang):
                    if event["type"] == "start":
                        ss.session_id = event["session_id"]
                    elif event["type"] in {"route", "tool", "thinking"}:
                        status.update(label=f"{event['label']}…")
                        if event["type"] != "thinking":
                            st.write(event["label"])
                    elif event["type"] == "reply":
                        reply = event
                    elif event["type"] == "error":
                        raise APIError(event["message"])
                status.update(label="Done", state="complete")
            except APIError as e:
                status.update(label="Problem", state="error")
                reply = {"reply": f"⚠️ {e.message}", "agent": "manager", "flags": ["connection_error"]}
    track_handoff(reply.get("handoff"))
    if reply["reply"].strip():
        ss.messages.append({"role": "assistant", "text": reply["reply"], "meta": reply})


def track_handoff(h: dict | None) -> None:
    if h and h["status"] in {"waiting", "connected"}:
        ss.handoff = {"next": h["next"], "status": h["status"], "ticket": h["ticket_id"], "agent": h["agent_name"]}
    elif h:
        ss.handoff = None


@st.fragment(run_every=3)
def watch_live_chat() -> None:
    """While talking to a person, fetch their new messages every 3 seconds."""
    h = ss.get("handoff")
    if not h or not ss.session_id:
        return
    try:
        state = api.handoff(ss.session_id, since=h["next"])
    except APIError:
        return
    if not state:
        return
    new = [m for m in state["messages"] if m["speaker"] != "customer"]
    for m in new:
        agent = "human" if m["speaker"] == "agent" else "manager"
        ss.messages.append({"role": "assistant", "text": m["text"],
                            "meta": {"agent": agent, "agent_name": state["agent_name"] if agent == "human" else ""}})
    changed = bool(new) or state["status"] != h["status"]
    h.update(next=state["next"], status=state["status"], agent=state["agent_name"])
    if state["status"] == "closed":
        ss.handoff = None
    if changed:
        st.rerun()


def live_chat_banner() -> None:
    h = ss.get("handoff")
    if not h:
        return
    if h["status"] == "connected":
        st.success(f"🧑‍💼 You're chatting with **{h['agent'] or 'our support team'}** · ticket {h['ticket']}")
    else:
        st.warning(f"🙋 Waiting for a support agent to join · ticket {h['ticket']} · you can keep typing")


# ============================================================================ sidebar
with st.sidebar:
    st.markdown("## 🛍️ ShopBot")
    st.caption("Your fashion shopping assistant · English · தமிழ் · हिन्दी")
    st.radio("Reply language", list(LANG_CHOICES), format_func=LANG_CHOICES.get, key="lang", horizontal=True,
             help="Auto follows the language you type in (Tamil, Hindi, Tanglish and Hinglish too)")
    ui = UI[ss.lang]
    st.button(ui["new"], on_click=new_chat, use_container_width=True)

    st.markdown(f"#### {ui['try']}")
    for ex in ui["examples"]:
        st.button(ex, key=f"ex_{ex}", on_click=send, args=(ex,), use_container_width=True)

    with st.expander("🛒 Your cart", expanded=False):
        if not ss.session_id:
            st.caption("Your cart is empty.")
        else:
            try:
                cart = api.cart(ss.session_id)
                if not cart.get("items"):
                    st.caption("Your cart is empty.")
                for item in cart.get("items", []):
                    st.markdown(f"**{item['qty']} × {item['name']}** ({item['color']}, {item['size']}) - ₹{item['line_total']:,}")
                if cart.get("items"):
                    st.markdown(f"**Total ₹{cart['total']:,}** (shipping ₹{cart['shipping_fee']})")
                    if cart.get("hint"):
                        st.caption(cart["hint"])
            except APIError as e:
                st.caption(e.message)

    with st.expander("📦 Track an order", expanded=False):
        with st.form("track"):
            oid = st.text_input("Order ID", placeholder="SB10002")
            email = st.text_input("Email used for the order", placeholder="priya@example.com")
            if st.form_submit_button("Track") and oid and email:
                try:
                    o = api.order(oid.strip().upper(), email=email.strip())
                    st.success(f"**{o['order_id']}: {o['status']}**\n\n{o['eta']}")
                    if o.get("courier"):
                        st.caption(f"{o['courier']} · {o['tracking_number']}")
                except APIError as e:
                    st.error(e.message)

    with st.expander("🔎 Browse products", expanded=False):
        q = st.text_input("Search", placeholder="kurti, saree, running shoes…", key="browse_q")
        if q:
            try:
                for p in api.products(q, limit=5):
                    st.markdown(f"**{p['name']}** · {p['color']}  \n₹{p['price']:,} ~~₹{p['mrp']:,}~~ "
                                f"({p['discount_pct']}% off)  \nSizes: {', '.join(p['sizes_in_stock'])}")
                    st.button("Ask about this", key=f"ask_{p['product_id']}", on_click=send,
                              args=(f"Tell me about the {p['name']} ({p['color']})",))
            except APIError as e:
                st.caption(e.message)

    try:
        h = api.health()
        backup = f" · backup: {h['models']['fallback']}" if h["models"].get("fallback") else ""
        framework = {"crewai": "CrewAI", "langgraph": "LangGraph"}.get(h["models"].get("framework", ""), "")
        framework = f"{framework} · " if framework else ""
        st.caption(f"🟢 Connected · {framework}{h['models']['agent']}{backup} · {h['mcp_tools']} tools")
    except APIError:
        st.caption("🔴 API offline - start it with `python scripts/run_api.py`")


# ============================================================================ main
st.markdown("### 🛍️ ShopBot")
if not ss.messages:
    st.info(UI[ss.lang]["welcome"])

render_messages()
live_chat_banner()
watch_live_chat()

typed = st.chat_input(UI[ss.lang]["placeholder"])
message = typed or ss.queued
if message:
    ss.queued = None
    ask(message)
    st.rerun()
