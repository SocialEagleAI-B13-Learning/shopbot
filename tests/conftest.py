"""Shared test fixtures: every test gets its own fresh store.xlsx, with the date frozen."""
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

TEST_DAY = "2026-12-09"          # a Wednesday; demo orders are placed relative to this


@pytest.fixture(autouse=True)
def _isolate_external_services(monkeypatch, tmp_path):
    """Tests never call paid/external services or write to the real logs, even with a real .env:
    no LangSmith uploads, keyword moderation instead of the OpenAI API, no escalation emails / Slack posts,
    and logs in a temp folder."""
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.setenv("MODERATION_PROVIDER", "keyword")
    monkeypatch.setenv("GUARDRAILS_LOG", str(tmp_path / "guardrails.jsonl"))
    # never send real escalation emails / Slack messages from tests
    for var in ("N8N_ESCALATION_WEBHOOK_URL", "GMAIL_APP_PASSWORD", "SLACK_WEBHOOK_URL"):
        monkeypatch.setenv(var, "")
    monkeypatch.setenv("NOTIFY_LOG", str(tmp_path / "notifications.jsonl"))
    # never talk to a real Ollama in tests, whatever .env says
    monkeypatch.setenv("USE_OFFLINE_LLM", "false")
    monkeypatch.setenv("LLM_FALLBACK_TO_OLLAMA", "false")


@pytest.fixture(scope="session")
def seeded_template(tmp_path_factory) -> Path:
    from seed_store import seed
    from datetime import date
    path = tmp_path_factory.mktemp("tpl") / "store.xlsx"
    seed(path, date.fromisoformat(TEST_DAY))
    return path


@pytest.fixture
def store_path(seeded_template, tmp_path, monkeypatch) -> Path:
    monkeypatch.setenv("SHOPBOT_TODAY", TEST_DAY)
    path = tmp_path / "store.xlsx"
    shutil.copy(seeded_template, path)
    return path


@pytest.fixture
def store(store_path):
    from app.store import Store
    return Store(store_path)


@pytest.fixture
def customer() -> dict:
    return {"name": "Test Buyer", "email": "buyer@example.com", "phone": "9876500000",
            "city": "Chennai", "address": "1 Anna Salai", "pincode": "600002"}
