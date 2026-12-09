"""Step 6 checkpoint: chat with the FULL ShopBot (Manager -> Order / Support agents).

    python scripts/chat_shopbot.py --demo
    python scripts/chat_shopbot.py

Each reply shows which agent answered, the detected intent and language, and quick-reply options.
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from agents.manager import ManagerAgent  # noqa: E402
from chat_order_agent import run_chat  # noqa: E402

DEMO = [
    "Vanakkam",
    "1",
    "I want 2 black t-shirts in size L",
    "Senthil Kumar, senthil@example.com, 9876543210, 12 Anna Salai, Chennai 600002. Pay by UPI",
    "yes",
    "How long do refunds take for UPI payments?",
    "Where is my order SB10002? Email priya@example.com",
    "मुझे शादी के लिए साड़ी चाहिए, 8000 रुपये तक",
    "What's the weather in Chennai?",
    "My saree from order SB10001 arrived torn. I want to talk to a person. Priya Raman, priya@example.com",
]

if __name__ == "__main__":
    asyncio.run(run_chat(ManagerAgent, DEMO, "ShopBot (Manager + Order + Support agents)"))
