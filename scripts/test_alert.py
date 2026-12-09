"""Send a TEST escalation alert to the support team, to check n8n / Gmail / Slack are set up.

    python scripts/test_alert.py

Uses N8N_ESCALATION_WEBHOOK_URL if set; otherwise (or if n8n fails) GMAIL_* and SLACK_WEBHOOK_URL directly.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # noqa: BLE001
    pass

from app.config import settings  # noqa: E402
from app.notify import Notifier  # noqa: E402


def main() -> None:
    print("Alert channels configured:")
    print(f"  n8n webhook : {settings.n8n_escalation_webhook_url or '(not set)'}")
    print(f"  Gmail       : {settings.gmail_sender or '(not set)'} -> {settings.support_team_email or '(not set)'}"
          f"  app password {'set' if settings.gmail_app_password else 'NOT set'}")
    print(f"  Slack       : {'webhook set' if settings.slack_webhook_url else '(not set)'} ({settings.slack_channel})")
    ticket = {"ticket_id": "TKT-TEST", "priority": "High", "category": "Escalation", "channel": "Live chat",
              "customer_name": "Test Customer", "customer_email": "test.customer@example.com", "order_id": "SB10001",
              "message": "TEST ALERT from ShopBot - please ignore. The customer's saree arrived torn.",
              "created_at": time.strftime("%Y-%m-%d %H:%M"), "session_id": "test"}
    transcript = [("Customer", "My saree arrived torn, I want to talk to a person"),
                  ("ShopBot", "I'm so sorry! Connecting you to a support agent (ticket TKT-TEST).")]
    print("\nSending test alert…")
    result = Notifier().notify_escalation(ticket, transcript)
    for channel, status in result.items():
        if channel != "delivered":
            print(f"  {channel:<6} {status}")
    if result["delivered"]:
        print("\n✅ Delivered - check the inbox of", settings.support_team_email, "and Slack", settings.slack_channel)
    else:
        print("\n⚠️  Not delivered. Set up n8n (README, Step 10) or GMAIL_APP_PASSWORD / SLACK_WEBHOOK_URL in .env.")


if __name__ == "__main__":
    main()
