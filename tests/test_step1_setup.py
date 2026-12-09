"""Step 1 tests: configuration and business rules (no network, no API key needed)."""
from pathlib import Path

import pytest

from app.config import ROOT_DIR, Settings, load_rules, rules

REQUIRED_FOLDERS = ["app", "config", "mcp_server", "agents", "rag", "guardrails", "api",
                    "ui", "data", "docs/faq", "tests", "eval", "n8n", "deploy", "scripts"]


@pytest.mark.parametrize("folder", REQUIRED_FOLDERS)
def test_project_folder_exists(folder):
    assert (ROOT_DIR / folder).is_dir()


def test_env_example_has_no_real_secrets():
    text = (ROOT_DIR / ".env.example").read_text(encoding="utf-8")
    for line in text.splitlines():
        if line.startswith(("OPENAI_API_KEY=", "GMAIL_APP_PASSWORD=", "SLACK_WEBHOOK_URL=")):
            assert line.split("=", 1)[1].strip() == "", f"Secret value committed: {line}"


def test_gitignore_protects_env():
    lines = (ROOT_DIR / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert ".env" in lines


def test_rules_load():
    assert rules["store"]["name"] == "ShopBot"
    assert rules["store"]["currency"] == "INR"


def test_rules_cached_same_object():
    assert load_rules() is load_rules()


@pytest.mark.parametrize("lang", ["en", "ta", "hi"])
def test_languages_configured(lang):
    assert lang in rules["store"]["languages"]


@pytest.mark.parametrize("mode", ["UPI", "Card", "NetBanking", "COD"])
def test_payment_modes(mode):
    assert mode in rules["payment"]["modes"]


def test_card_storage_is_masked_only():
    assert rules["payment"]["card_storage"] == "masked_last4_only"


@pytest.mark.parametrize("zone", ["metro", "tier2", "other"])
def test_delivery_days_are_valid_ranges(zone):
    lo, hi = rules["shipping"]["delivery_days"][zone]
    assert 1 <= lo <= hi <= 10


def test_metro_faster_than_other():
    d = rules["shipping"]["delivery_days"]
    assert d["metro"][1] <= d["tier2"][0] <= d["other"][0]


def test_shipping_fees_positive():
    s = rules["shipping"]
    assert s["free_shipping_threshold"] > s["standard_fee"] > 0
    assert s["express_fee"] > s["standard_fee"]


def test_cod_limits():
    assert rules["payment"]["cod"]["max_order_value"] > rules["limits"]["min_order_value"]


def test_return_and_exchange_windows():
    r = rules["returns"]
    assert 0 < r["return_window_days"] <= r["exchange_window_days"]


def test_cancellation_status_is_in_flow():
    assert rules["cancellation"]["allowed_until_status"] in rules["order_statuses"]["flow"]


def test_status_flow_order():
    flow = rules["order_statuses"]["flow"]
    assert flow[0] == "Placed" and flow[-1] == "Delivered"
    assert len(flow) == len(set(flow))


def test_settings_defaults(monkeypatch):
    monkeypatch.delenv("OPENAI_MODEL_ROUTER", raising=False)
    s = Settings()
    assert s.model_router == "gpt-5.6-luna"
    assert s.store_excel_path.name == "store.xlsx"
    assert s.store_excel_path.is_absolute()


def test_settings_mask_secrets(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-1234567890ABCD")
    masked = Settings().masked()
    assert masked["openai_api_key"] == "****ABCD"
    assert "sk-test" not in str(masked)


def test_settings_mask_empty_secret(monkeypatch):
    monkeypatch.setenv("GMAIL_APP_PASSWORD", "")
    assert Settings().masked()["gmail_app_password"] == "(not set)"


def test_offline_flag_parsing(monkeypatch):
    monkeypatch.setenv("USE_OFFLINE_LLM", "true")
    assert Settings().use_offline_llm is True
    monkeypatch.setenv("USE_OFFLINE_LLM", "no")
    assert Settings().use_offline_llm is False


# ---------- API key diagnostics (scripts/check_setup.py) ----------
import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location("check_setup", ROOT_DIR / "scripts" / "check_setup.py")
check_setup = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check_setup)


def _run_key_check(key, tmp_path, capsys):
    env = tmp_path / ".env"
    env.write_text(f"OPENAI_API_KEY={key}\n", encoding="utf-8")
    check_setup.check_api_key(key, env)
    return capsys.readouterr().out


@pytest.mark.parametrize("key,expected", [
    ("", "empty"),
    ("lsv2_pt_abc123", "LangSmith"),
    ("abc-123", "should start with 'sk-'"),
    ('sk-proj-abc"def', "quotes"),
    ("sk-proj-short", "looks short"),
    ("sk-proj-" + "a" * 150, "format looks right"),
])
def test_api_key_diagnostics(key, expected, tmp_path, capsys):
    assert expected in _run_key_check(key, tmp_path, capsys)


def test_langsmith_key_not_committed():
    text = (ROOT_DIR / ".env.example").read_text(encoding="utf-8")
    assert "LANGSMITH_API_KEY=\n" in text
