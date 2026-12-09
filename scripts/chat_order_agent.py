"""Step 4 checkpoint: chat with the Order agent (real OpenAI model) in your terminal.

    python scripts/chat_order_agent.py            # interactive chat
    python scripts/chat_order_agent.py --demo     # scripted demo in English, Tamil and Hindi
    python scripts/chat_order_agent.py --real-store   # use data/store.xlsx itself (default: a temp copy)

Type 'exit' to quit, 'new' to start a new session.
With LangSmith on, type 'good' or 'bad <comment>' to rate the last reply (feedback lands on its trace).
"""
from __future__ import annotations

import argparse
import asyncio
import shutil
import sys
import tempfile
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stdin.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # noqa: BLE001
    pass

from agents import tracing  # noqa: E402
from agents.mcp_bridge import MCPToolbox  # noqa: E402
from agents.base import AgentReply, BaseAgent  # noqa: E402
from agents.order_agent import OrderAgent  # noqa: E402
from app.config import settings  # noqa: E402

if sys.platform == "win32":
    import os as _os
    _os.system("")          # turns on colour support in the Windows console

DIM, BOLD, GREEN, YELLOW, RED, RESET = "\033[2m", "\033[1m", "\033[32m", "\033[33m", "\033[31m", "\033[0m"

DEMO = [
    "Hi! Show me black t-shirts for men",
    "I want 2 of the classic one in size L",
    "My details: Senthil Kumar, senthil@example.com, 9876543210, 12 Anna Salai, Chennai 600002. Pay by UPI",
    "yes",
    "I need an outfit for my cousin's wedding, for women, under 8000 rupees",
    "Where is my order SB10002? My email is priya@example.com",
    "என் ஆர்டர் SB10001 ல இருக்கிற குர்தி சைஸ் சின்னதா இருக்கு, return பண்ணணும். Email priya@example.com",
    "मुझे लाल साड़ी चाहिए, 3000 रुपये से कम",
    "My card number is 4111 1111 1111 1111, use it",
]


def show(reply: AgentReply, elapsed: float) -> None:
    if reply.agent:
        route = reply.agent + (f" · {reply.intent}" if reply.intent else "") + (f" · {reply.language}" if reply.language else "")
        print(f"{DIM}  [{route}]{RESET}")
    if reply.events:
        parts = [f"{e['tool']}{'' if e['ok'] else ' ✗ ' + str(e['error'])}" for e in reply.events]
        print(f"{DIM}  tools: {', '.join(parts)}  ({elapsed:.1f}s){RESET}")
    if reply.needs_confirmation:
        print(f"{YELLOW}{BOLD}┌─ Needs your confirmation ─────────────────────────{RESET}")
        for line in reply.text.splitlines():
            print(f"{YELLOW}│{RESET} {line}")
        print(f"{YELLOW}└───────────────────────────────────────────────────{RESET}")
    else:
        print(f"{GREEN}{BOLD}ShopBot:{RESET} {reply.text}")
    if reply.sources:
        print(f"{DIM}  sources: {' | '.join(reply.sources[:3])}{RESET}")
    if reply.options:
        print(f"{DIM}  options: " + "   ".join(f"[{o['value']}] {o['label']}" for o in reply.options) + RESET)


async def ask(agent, session: str, text: str) -> AgentReply:
    t = time.time()
    reply = await agent.chat(session, text)
    show(reply, time.time() - t)
    return reply


async def run_chat(agent_cls, demo: list[str], title: str) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--real-store", action="store_true")
    args = ap.parse_args()

    if not settings.store_excel_path.exists():
        print("store.xlsx not found. Run first:  python scripts/seed_store.py")
        return
    store = settings.store_excel_path
    if not args.real_store:
        store = Path(tempfile.mkdtemp()) / "store_chat.xlsx"
        shutil.copy(settings.store_excel_path, store)

    print(f"{BOLD}{title}{RESET}  model={settings.model_agent}  "
          f"store={'REAL' if args.real_store else 'temp copy'}")
    if tracing.tracing_enabled():
        print(f"{DIM}LangSmith tracing ON -> project '{tracing.project_name()}' (emails/phones/cards masked){RESET}")
    else:
        print(f"{DIM}LangSmith tracing off (set LANGSMITH_TRACING=true in .env to turn on){RESET}")

    try:
        async with MCPToolbox(env={"STORE_EXCEL_PATH": str(store)}) as toolbox:
            async with agent_cls(toolbox=toolbox) as agent:
                session = f"cli-{uuid.uuid4().hex[:6]}"
                if args.demo:
                    for text in demo:
                        print(f"\n{BOLD}You:{RESET} {text}")
                        await ask(agent, session, text)
                    return
                print("Type your message. 'new' = new session, 'good'/'bad' = rate last reply, 'exit' = quit.\n")
                last: AgentReply | None = None
                while True:
                    text = (await asyncio.to_thread(input, f"{BOLD}You:{RESET} ")).strip()
                    if text.lower() in {"exit", "quit"}:
                        break
                    if text.lower() == "new":
                        session = f"cli-{uuid.uuid4().hex[:6]}"
                        print(f"{DIM}  new session {session}{RESET}")
                        continue
                    if text.lower().startswith(("good", "bad")) and len(text.split()) <= 12 and last:
                        good = text.lower().startswith("good")
                        comment = text.split(" ", 1)[1] if " " in text else None
                        sent = agent.feedback(last, good, comment)
                        print(f"{DIM}  feedback {'sent to LangSmith' if sent else 'not sent (tracing off)'}{RESET}")
                        continue
                    if text:
                        last = await ask(agent, session, text)
    except Exception as exc:  # noqa: BLE001
        name = type(exc).__name__
        msg = str(exc)
        print(f"\n{RED}Error: {name}: {msg[:300]}{RESET}")
        if "401" in msg or "AuthenticationError" in name:
            print("-> Check OPENAI_API_KEY in .env (run: python scripts/check_setup.py --online)")
        elif "model" in msg.lower() and ("not found" in msg.lower() or "does not exist" in msg.lower()):
            print(f"-> Your key cannot use '{settings.model_agent}'. Change OPENAI_MODEL_AGENT in .env.")
        elif "Connection" in name or "connect" in msg.lower():
            print("-> Could not reach OpenAI. Check your internet connection.")
    finally:
        tracing.flush()


if __name__ == "__main__":
    asyncio.run(run_chat(OrderAgent, DEMO, "ShopBot Order Agent"))
