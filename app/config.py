"""Central settings for ShopBot.

Every other module imports from here:
    from app.config import settings, rules

`settings` comes from the .env file, `rules` comes from config/business_rules.yaml.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import yaml
from dotenv import load_dotenv

# Project root = folder that contains this "app" package
ROOT_DIR = Path(__file__).resolve().parent.parent
ENV_FILE = ROOT_DIR / ".env"
# override=True: values in .env win over old variables saved in Windows / the shell
load_dotenv(ENV_FILE, override=True)


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def _env_bool(name: str, default: bool = False) -> bool:
    return _env(name, str(default)).lower() in {"1", "true", "yes", "on"}


def _path(value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else ROOT_DIR / p


@dataclass(frozen=True)
class Settings:
    # OpenAI
    openai_api_key: str = field(default_factory=lambda: _env("OPENAI_API_KEY"))
    model_router: str = field(default_factory=lambda: _env("OPENAI_MODEL_ROUTER", "gpt-5.6-luna"))
    model_agent: str = field(default_factory=lambda: _env("OPENAI_MODEL_AGENT", "gpt-5.6-terra"))
    embedding_model: str = field(default_factory=lambda: _env("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"))
    moderation_model: str = field(default_factory=lambda: _env("OPENAI_MODERATION_MODEL", "omni-moderation-latest"))

    # Offline fallback
    use_offline_llm: bool = field(default_factory=lambda: _env_bool("USE_OFFLINE_LLM"))
    ollama_base_url: str = field(default_factory=lambda: _env("OLLAMA_BASE_URL", "http://localhost:11434"))
    ollama_model: str = field(default_factory=lambda: _env("OLLAMA_MODEL", "hermes3"))
    # Agent framework: crewai (default) or langgraph (the original, kept as a backup)
    agent_framework: str = field(default_factory=lambda: (_env("AGENT_FRAMEWORK", "crewai") or "crewai").lower())
    # CrewAI model connector: native (crewai.LLM) or langchain (same models as the LangGraph agents)
    crewai_llm: str = field(default_factory=lambda: (_env("CREWAI_LLM", "native") or "native").lower())
    # Use Hermes automatically when OpenAI fails (no internet, quota, outage)
    llm_fallback_to_ollama: bool = field(default_factory=lambda: _env_bool("LLM_FALLBACK_TO_OLLAMA"))
    # Ollama's default context (2-4K tokens) is too small for ShopBot's prompt + 21 tool schemas
    ollama_num_ctx: int = field(default_factory=lambda: int(_env("OLLAMA_NUM_CTX", "16384") or 16384))

    # Data
    store_excel_path: Path = field(default_factory=lambda: _path(_env("STORE_EXCEL_PATH", "data/store.xlsx")))
    chroma_dir: Path = field(default_factory=lambda: _path(_env("CHROMA_DIR", "data/chroma")))
    faq_dir: Path = ROOT_DIR / "docs" / "faq"

    # Knowledge graph (Neo4j). KG_BACKEND: auto = Neo4j if reachable else in-memory; neo4j; memory
    kg_backend: str = field(default_factory=lambda: _env("KG_BACKEND", "auto"))
    neo4j_uri: str = field(default_factory=lambda: _env("NEO4J_URI"))
    neo4j_username: str = field(default_factory=lambda: _env("NEO4J_USERNAME", "neo4j"))
    neo4j_password: str = field(default_factory=lambda: _env("NEO4J_PASSWORD"))
    neo4j_database: str = field(default_factory=lambda: _env("NEO4J_DATABASE"))

    # Escalation
    support_team_email: str = field(default_factory=lambda: _env("SUPPORT_TEAM_EMAIL", "senthilkumarvaratharajan@hotmail.com"))
    gmail_sender: str = field(default_factory=lambda: _env("GMAIL_SENDER"))
    gmail_app_password: str = field(default_factory=lambda: _env("GMAIL_APP_PASSWORD"))
    slack_channel: str = field(default_factory=lambda: _env("SLACK_CHANNEL", "#support-escalations"))
    slack_webhook_url: str = field(default_factory=lambda: _env("SLACK_WEBHOOK_URL"))
    n8n_escalation_webhook_url: str = field(default_factory=lambda: _env("N8N_ESCALATION_WEBHOOK_URL"))

    # API
    admin_api_key: str = field(default_factory=lambda: _env("ADMIN_API_KEY"))
    cors_origins: str = field(default_factory=lambda: _env("CORS_ORIGINS", "http://localhost:8601,http://127.0.0.1:8601"))
    mcp_transport: str = field(default_factory=lambda: _env("MCP_TRANSPORT", "memory"))

    # App
    api_base_url: str = field(default_factory=lambda: _env("API_BASE_URL", "http://localhost:8100"))
    app_env: str = field(default_factory=lambda: _env("APP_ENV", "dev"))
    log_level: str = field(default_factory=lambda: _env("LOG_LEVEL", "INFO"))

    def masked(self) -> dict:
        """Settings safe to print: secrets show only their last 4 characters."""
        secret_fields = {"openai_api_key", "gmail_app_password", "slack_webhook_url",
                         "n8n_escalation_webhook_url", "neo4j_password", "admin_api_key"}
        out = {}
        for key, value in self.__dict__.items():
            if key in secret_fields:
                out[key] = f"****{value[-4:]}" if value else "(not set)"
            else:
                out[key] = str(value)
        return out


@lru_cache
def load_rules(path: Path | None = None) -> dict:
    rules_path = path or ROOT_DIR / "config" / "business_rules.yaml"
    with open(rules_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


settings = Settings()
rules = load_rules()
