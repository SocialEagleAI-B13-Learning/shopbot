"""Step 5 checkpoint: chat with the Support agent (FAQ answers with sources + escalation).

    python scripts/chat_support_agent.py --demo
    python scripts/chat_support_agent.py
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from agents.support_agent import SupportAgent  # noqa: E402
from chat_order_agent import run_chat  # noqa: E402

DEMO = [
    "How long do refunds take for COD orders?",
    "எனக்கு குர்தி size சரியில்லை, exchange பண்ண முடியுமா?",
    "क्या आप कैश ऑन डिलीवरी देते हैं? लिमिट कितनी है?",
    "Do you sell laptops?",
    "Will you ever ask for my OTP?",
    "My saree arrived torn!! I want to talk to a real person.",
    "Priya Raman, priya@example.com, order SB10001",
]

if __name__ == "__main__":
    asyncio.run(run_chat(SupportAgent, DEMO, "ShopBot Support Agent"))
