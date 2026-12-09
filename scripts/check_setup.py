"""Step 1 checkpoint: verifies your machine is ready for ShopBot.

Run from the project folder with the virtual environment active:
    python scripts/check_setup.py            # offline checks
    python scripts/check_setup.py --online   # also tests your OpenAI key and models
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Windows consoles may not be UTF-8; avoid crashing on the rupee symbol
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # noqa: BLE001
    pass

OK, WARN, FAIL = "[ OK ]", "[WARN]", "[FAIL]"
problems = 0


def report(status: str, msg: str) -> None:
    global problems
    if status == FAIL:
        problems += 1
    print(f"{status} {msg}")


def check_python() -> None:
    v = sys.version_info
    ver = f"{v.major}.{v.minor}.{v.micro}"
    if (v.major, v.minor) in {(3, 11), (3, 12), (3, 13)}:
        report(OK, f"Python {ver}")
    elif (v.major, v.minor) >= (3, 14):
        report(WARN, f"Python {ver} is very new; some AI libraries may not support it yet. "
                     "Use Python 3.12 for this project (see README).")
    else:
        report(FAIL, f"Python {ver} is too old. Install Python 3.12.")
    in_venv = sys.prefix != sys.base_prefix
    report(OK if in_venv else WARN,
           "Virtual environment active" if in_venv else "Virtual environment NOT active (run .venv\\Scripts\\activate)")


PACKAGES = {
    "openai": "openai", "dotenv": "python-dotenv", "yaml": "pyyaml", "pydantic": "pydantic",
    "openpyxl": "openpyxl", "pandas": "pandas", "filelock": "filelock",
    "fastapi": "fastapi", "uvicorn": "uvicorn", "httpx": "httpx", "streamlit": "streamlit",
    "langchain": "langchain", "langchain_openai": "langchain-openai", "langgraph": "langgraph",
    "langchain_mcp_adapters": "langchain-mcp-adapters", "mcp": "mcp", "chromadb": "chromadb",
    "networkx": "networkx", "rapidfuzz": "rapidfuzz", "pytest": "pytest", "neo4j": "neo4j",
}


def check_packages() -> None:
    missing = []
    for module, pip_name in PACKAGES.items():
        try:
            importlib.import_module(module)
        except Exception:
            missing.append(pip_name)
    if missing:
        report(FAIL, "Missing packages: " + ", ".join(missing) + "  -> pip install -r requirements.txt")
    else:
        report(OK, f"All {len(PACKAGES)} required packages import correctly")


def check_folders() -> None:
    needed = ["app", "config", "mcp_server", "agents", "rag", "guardrails", "api", "ui",
              "data", "docs/faq", "tests", "eval", "n8n", "deploy", "scripts", "logs"]
    missing = [d for d in needed if not (ROOT / d).is_dir()]
    report(FAIL if missing else OK,
           f"Missing folders: {missing}" if missing else f"Project structure OK ({len(needed)} folders)")


def check_api_key(key: str, env_file: Path) -> bool:
    """Explain the common reasons OpenAI answers 401 'Incorrect API key'."""
    from dotenv import dotenv_values

    file_key = (dotenv_values(env_file).get("OPENAI_API_KEY") or "").strip()
    if not key:
        report(FAIL, "OPENAI_API_KEY is empty in .env")
        return False
    if key.startswith("lsv2_"):
        report(FAIL, "OPENAI_API_KEY holds a LangSmith key (lsv2_...). Put it in LANGSMITH_API_KEY "
                     "and paste your OpenAI key (sk-...) in OPENAI_API_KEY")
        return False
    if not key.startswith("sk-"):
        report(FAIL, f"OPENAI_API_KEY should start with 'sk-' (yours starts with '{key[:4]}...')")
        return False
    if key != key.strip() or any(c in key for c in " \t\"'<>"):
        report(FAIL, "OPENAI_API_KEY contains spaces, quotes or < > - paste only the key itself")
        return False
    if len(key) < 100 and key.startswith("sk-proj-"):
        report(WARN, f"OPENAI_API_KEY looks short ({len(key)} chars); project keys are usually "
                     "150+ chars. It may have been cut off while copying")
    if file_key and file_key != key:
        report(WARN, "The key in .env differs from the one loaded - check for a duplicate "
                     "OPENAI_API_KEY line in .env")
    report(OK, f"OPENAI_API_KEY format looks right (sk-...{key[-4:]}, {len(key)} chars)")
    return True


def check_env_and_rules():
    env_file = ROOT / ".env"
    if not env_file.exists():
        report(FAIL, ".env not found -> run: copy .env.example .env  and add your OpenAI key")
        return None
    report(OK, ".env file found")

    from app.config import rules, settings

    key_ok = check_api_key(settings.openai_api_key, env_file)
    report(OK, f"Models: router={settings.model_router}, agent={settings.model_agent}, "
               f"embeddings={settings.embedding_model}")
    report(OK, f"Business rules loaded: store={rules['store']['name']}, "
               f"return window={rules['returns']['return_window_days']} days, "
               f"free shipping >= {rules['store']['currency_symbol']}{rules['shipping']['free_shipping_threshold']}")
    for name in ("gmail_app_password", "slack_webhook_url", "n8n_escalation_webhook_url"):
        if not getattr(settings, name):
            report(WARN, f"{name.upper()} not set yet (needed in Step 10, fine for now)")
    return settings if key_ok else None


def check_langsmith(online: bool) -> None:
    import os
    if os.getenv("LANGSMITH_TRACING", "").strip().lower() != "true":
        report(OK, "LangSmith tracing off (optional - set LANGSMITH_TRACING=true to turn on)")
        return
    key = os.getenv("LANGSMITH_API_KEY", "").strip()
    if not key:
        report(FAIL, "LANGSMITH_TRACING=true but LANGSMITH_API_KEY is empty")
        return
    if not key.startswith("lsv2_"):
        report(WARN, "LANGSMITH_API_KEY usually starts with 'lsv2_' - please double-check it")
    project = os.getenv("LANGSMITH_PROJECT", "shopbot")
    if not online:
        report(OK, f"LangSmith configured (project '{project}') - run with --online to test the key")
        return
    try:
        from langsmith import Client
        next(iter(Client().list_projects(limit=1)), None)
        report(OK, f"LangSmith key works - traces will go to project '{project}'")
    except Exception as exc:  # noqa: BLE001
        report(FAIL, f"LangSmith rejected the key or is unreachable: {type(exc).__name__}: {str(exc)[:120]}")


def check_neo4j(online: bool) -> None:
    from app.config import Settings
    s = Settings()
    if not s.neo4j_uri:
        report(OK, "Knowledge graph: in-memory (set NEO4J_URI in .env to use Neo4j)")
        return
    if not s.neo4j_password:
        report(FAIL, "NEO4J_URI is set but NEO4J_PASSWORD is empty")
        return
    if not online:
        report(OK, f"Neo4j configured ({s.neo4j_uri}) - run with --online to test the connection")
        return
    try:
        from app.knowledge_graph.backends import Neo4jGraph
        g = Neo4jGraph(s.neo4j_uri, s.neo4j_username, s.neo4j_password, s.neo4j_database or None,
                       connect_timeout=5)
        g.ping()
        products = g.stats().get("Product", 0)
        g.close()
        report(OK, f"Neo4j connected ({s.neo4j_uri}) - ShopBot products in graph: {products}"
                   + ("" if products else "  -> run: python scripts/build_graph.py"))
    except Exception as exc:  # noqa: BLE001
        report(FAIL if s.kg_backend == "neo4j" else WARN,
               f"Neo4j not reachable ({type(exc).__name__}: {str(exc)[:100]}). "
               "Is the database started? ShopBot will use the in-memory graph meanwhile.")


def check_online(settings) -> None:
    from openai import OpenAI

    client = OpenAI(api_key=settings.openai_api_key)
    try:
        client.models.list()
    except Exception as exc:  # noqa: BLE001
        report(FAIL, f"OpenAI rejected the key: {type(exc).__name__}: {str(exc)[:110]}")
        if "401" in str(exc):
            print("       -> Create a NEW key at https://platform.openai.com/api-keys, copy it with the\n"
                  "          copy button, replace the value in .env, save, and run this check again.\n"
                  "          Also check the key's project is active and not restricted.")
        elif "Connection" in type(exc).__name__:
            print("       -> Could not reach api.openai.com. Check your internet, VPN or office firewall.")
        return
    for model in {settings.model_router, settings.model_agent, settings.embedding_model,
                  settings.moderation_model}:
        try:
            client.models.retrieve(model)
            report(OK, f"Model available to your key: {model}")
        except Exception as exc:  # noqa: BLE001
            report(FAIL, f"Model '{model}' not available: {type(exc).__name__}: {str(exc)[:120]}")
    try:
        resp = client.responses.create(model=settings.model_router,
                                       input="Reply with exactly: ShopBot ready")
        report(OK, f"Live test reply from {settings.model_router}: {resp.output_text.strip()!r}")
    except Exception as exc:  # noqa: BLE001
        report(FAIL, f"Live call failed: {type(exc).__name__}: {str(exc)[:160]}")
        if "401" in str(exc):
            print("       -> OpenAI does not accept this key. Create a NEW key at "
                  "https://platform.openai.com/api-keys,\n          copy it with the copy button, "
                  "replace the value in .env, save, and run this check again.")
        elif "429" in str(exc) or "quota" in str(exc).lower():
            print("       -> Key works but has no credit. Add billing at "
                  "https://platform.openai.com/settings/organization/billing")


def main() -> int:
    print("=" * 60)
    print(" ShopBot - Step 1 setup check")
    print("=" * 60)
    check_python()
    check_packages()
    check_folders()
    settings = None
    try:
        settings = check_env_and_rules()
    except Exception as exc:  # noqa: BLE001
        report(FAIL, f"Could not load settings: {exc}")
    if "--online" in sys.argv and settings and settings.openai_api_key:
        check_online(settings)
    try:
        check_neo4j("--online" in sys.argv)
    except Exception as exc:  # noqa: BLE001
        report(WARN, f"Could not check Neo4j: {exc}")
    try:
        check_langsmith("--online" in sys.argv)
    except Exception as exc:  # noqa: BLE001
        report(WARN, f"Could not check LangSmith: {exc}")
    print("-" * 60)
    print("All good! Setup complete." if problems == 0 else f"{problems} problem(s) to fix above.")
    return 0 if problems == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
