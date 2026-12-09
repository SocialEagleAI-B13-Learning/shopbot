"""Escalation alerts to the human support team.

Order of delivery:
  1. n8n webhook (N8N_ESCALATION_WEBHOOK_URL) -> your n8n workflow sends the Gmail email + Slack message
  2. if n8n is not set up or fails: send directly
       - email via Gmail SMTP  (GMAIL_SENDER + GMAIL_APP_PASSWORD -> SUPPORT_TEAM_EMAIL)
       - Slack via an incoming webhook (SLACK_WEBHOOK_URL)
  3. nothing configured: the alert is only logged - the Support Console still shows the ticket.

Every attempt is written to logs/notifications.jsonl. Card numbers / OTPs are masked in the transcript.
"""
from __future__ import annotations

import html
import json
import logging
import os
import smtplib
import time
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path
from typing import Any

import httpx

from app.config import ROOT_DIR, Settings
from guardrails.pii import mask_cards, mask_secrets

log = logging.getLogger("shopbot.notify")
PRIORITY_EMOJI = {"Urgent": "🔴", "High": "🟠", "Normal": "🟢", "Low": "⚪"}


def _clean(text: str) -> str:
    text, _ = mask_cards(str(text))
    text, _ = mask_secrets(text)
    return text


def build_alert(ticket: dict, transcript: list[tuple[str, str]] | None = None,
                settings: Settings | None = None) -> dict[str, Any]:
    """Everything n8n (or the direct senders) needs, including ready-made email HTML and Slack text."""
    s = settings or Settings()
    ui = os.getenv("UI_BASE_URL", "http://localhost:8601").rstrip("/")
    console = f"{ui}/Support_Console"
    lines = [(who, _clean(text)[:400]) for who, text in (transcript or [])[-10:]]
    pe = PRIORITY_EMOJI.get(ticket.get("priority", ""), "🟢")
    who = ticket.get("customer_name") or ticket.get("customer_email") or "A customer"
    subject = f"{pe} [{ticket.get('priority', 'Normal')}] ShopBot escalation {ticket['ticket_id']} - {who}"

    rows = "".join(f"<tr><td style='padding:4px 8px;color:#666'>{html.escape(k)}</td>"
                   f"<td style='padding:4px 8px'><b>{html.escape(str(v or '-'))}</b></td></tr>"
                   for k, v in [("Ticket", ticket["ticket_id"]), ("Priority", ticket.get("priority")),
                                ("Customer", who), ("Email", ticket.get("customer_email")),
                                ("Order", ticket.get("order_id")), ("Channel", ticket.get("channel")),
                                ("Created", ticket.get("created_at"))])
    chat = "".join(f"<p style='margin:4px 0'><b>{html.escape(w)}:</b> {html.escape(t)}</p>" for w, t in lines)
    email_html = (f"<div style='font-family:Arial,sans-serif;font-size:14px'>"
                  f"<h2 style='margin:0 0 8px'>🙋 A customer wants to talk to a person</h2>"
                  f"<p style='background:#FFF4E5;padding:10px;border-radius:6px'>{html.escape(_clean(ticket.get('message', '')))}</p>"
                  f"<table>{rows}</table>"
                  + (f"<h3>Conversation with ShopBot</h3>{chat}" if chat else "")
                  + f"<p><a href='{console}' style='background:#C2410C;color:#fff;padding:10px 16px;"
                  f"border-radius:6px;text-decoration:none'>Open Support Console &amp; join the chat</a></p>"
                  f"<p style='color:#888;font-size:12px'>Please respond within the promised time. - ShopBot</p></div>")
    slack_text = (f"{pe} *ShopBot escalation {ticket['ticket_id']}* ({ticket.get('priority', 'Normal')})\n"
                  f"*Customer:* {who}  |  *Order:* {ticket.get('order_id') or '-'}\n"
                  f"> {_clean(ticket.get('message', ''))[:300]}\n"
                  f"<{console}|Open the Support Console to join the live chat>")
    return {
        "event": "escalation", "ticket_id": ticket["ticket_id"], "priority": ticket.get("priority"),
        "category": ticket.get("category"), "customer_name": ticket.get("customer_name"),
        "customer_email": ticket.get("customer_email"), "order_id": ticket.get("order_id"),
        "message": _clean(ticket.get("message", "")), "created_at": ticket.get("created_at"),
        "session_id": ticket.get("session_id"), "transcript": [{"speaker": w, "text": t} for w, t in lines],
        "support_email": s.support_team_email, "slack_channel": s.slack_channel, "console_url": console,
        "email_subject": subject, "email_html": email_html, "slack_text": slack_text,
    }


class Notifier:
    def __init__(self, settings: Settings | None = None, log_path: Path | str | None = None,
                 timeout: float = 8.0):
        self.s = settings or Settings()
        self.timeout = timeout
        self.log_path = Path(log_path or os.getenv("NOTIFY_LOG") or ROOT_DIR / "logs" / "notifications.jsonl")

    # ------------------------------------------------------------------ channels
    def _n8n(self, alert: dict) -> str:
        if not self.s.n8n_escalation_webhook_url:
            return "not_configured"
        headers = {}
        token = os.getenv("N8N_WEBHOOK_TOKEN", "").strip()
        if token:
            headers["X-ShopBot-Token"] = token
        r = httpx.post(self.s.n8n_escalation_webhook_url, json=alert, headers=headers, timeout=self.timeout)
        r.raise_for_status()
        return "sent"

    def _email(self, alert: dict) -> str:
        if not (self.s.gmail_sender and self.s.gmail_app_password and self.s.support_team_email):
            return "not_configured"
        msg = MIMEMultipart("alternative")
        msg["Subject"], msg["From"], msg["To"] = alert["email_subject"], self.s.gmail_sender, self.s.support_team_email
        msg.attach(MIMEText(alert["email_html"], "html", "utf-8"))
        with smtplib.SMTP("smtp.gmail.com", 587, timeout=self.timeout) as smtp:
            smtp.starttls()
            smtp.login(self.s.gmail_sender, self.s.gmail_app_password.replace(" ", ""))
            smtp.sendmail(self.s.gmail_sender, [self.s.support_team_email], msg.as_string())
        return "sent"

    def _slack(self, alert: dict) -> str:
        if not self.s.slack_webhook_url:
            return "not_configured"
        r = httpx.post(self.s.slack_webhook_url, json={"text": alert["slack_text"]}, timeout=self.timeout)
        r.raise_for_status()
        return "sent"

    @staticmethod
    def _attempt(fn, alert: dict) -> str:
        try:
            return fn(alert)
        except Exception as exc:  # noqa: BLE001 - an alert failure must never break the chat
            return f"failed: {type(exc).__name__}: {str(exc)[:150]}"

    # ------------------------------------------------------------------ main
    def notify_escalation(self, ticket: dict, transcript: list[tuple[str, str]] | None = None) -> dict:
        alert = build_alert(ticket, transcript, self.s)
        result = {"n8n": self._attempt(self._n8n, alert)}
        if result["n8n"] != "sent":                      # fallback: send directly
            result["email"] = self._attempt(self._email, alert)
            result["slack"] = self._attempt(self._slack, alert)
        result["delivered"] = any(v == "sent" for v in result.values())
        self._log(ticket["ticket_id"], result)
        if not result["delivered"]:
            log.warning("Escalation %s not delivered to any channel: %s", ticket["ticket_id"], result)
        return result

    def _log(self, ticket_id: str, result: dict) -> None:
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "ticket_id": ticket_id, **result},
                                   ensure_ascii=False) + "\n")
        except OSError:
            pass
