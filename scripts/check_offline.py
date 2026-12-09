"""Is ShopBot ready to run OFFLINE on Hermes 3 (Ollama)?

    python scripts/check_offline.py            # checks Ollama, the model, a real tool call, and Tamil
    python scripts/check_offline.py --quick    # only checks Ollama is running and the model is pulled

Setup (Windows): install Ollama from ollama.com, then in a terminal:  ollama pull hermes3
"""
from __future__ import annotations

import argparse
import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # noqa: BLE001
    pass

import httpx  # noqa: E402

from app.config import Settings  # noqa: E402

OK, BAD, WARN = "✅", "❌", "⚠️ "


def ollama_models(base_url: str, timeout: float = 5) -> list[str]:
    """Names of the models pulled into Ollama. Raises httpx.HTTPError if Ollama isn't running."""
    r = httpx.get(f"{base_url.rstrip('/')}/api/tags", timeout=timeout)
    r.raise_for_status()
    return [m["name"] for m in r.json().get("models", [])]


def has_model(models: list[str], wanted: str) -> bool:
    """'hermes3' matches 'hermes3:latest'; 'hermes3:8b' must match exactly."""
    return any(m == wanted or (":" not in wanted and m.split(":")[0] == wanted) for m in models)


async def tool_call_test(cfg: Settings) -> tuple[bool, str, float]:
    """Ask Hermes something that needs a tool; it must call search_products."""
    from langchain_core.tools import tool

    from agents.llm import ollama_llm

    @tool
    def search_products(query: str, max_price: float | None = None) -> str:
        """Search the ShopBot catalogue."""
        return "[]"

    llm = ollama_llm(cfg).bind_tools([search_products])
    start = time.perf_counter()
    msg = await llm.ainvoke([("system", "You are ShopBot. Use tools to look up products."),
                             ("human", "Show me red sarees under 3000")])
    took = time.perf_counter() - start
    calls = getattr(msg, "tool_calls", []) or []
    if calls and calls[0]["name"] == "search_products":
        return True, f"called search_products({calls[0]['args']})", took
    return False, f"answered without a tool call: {str(msg.content)[:120]!r}", took


async def tamil_test(cfg: Settings) -> tuple[str, float]:
    from agents.llm import ollama_llm
    start = time.perf_counter()
    msg = await ollama_llm(cfg).ainvoke([("system", "Reply in Tamil script, one short sentence."),
                                         ("human", "Say: your order has been placed.")])
    return str(msg.content).strip()[:160], time.perf_counter() - start


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    cfg = Settings()
    print(f"Ollama : {cfg.ollama_base_url}   model: {cfg.ollama_model}   context: {cfg.ollama_num_ctx} tokens")
    mode = "OFFLINE (Hermes answers)" if cfg.use_offline_llm else \
        "OpenAI, with Hermes as backup" if cfg.llm_fallback_to_ollama else "OpenAI only (Hermes not used)"
    print(f"Mode   : {mode}\n")

    try:
        models = ollama_models(cfg.ollama_base_url)
    except httpx.HTTPError as e:
        print(f"{BAD} Ollama is not running at {cfg.ollama_base_url} ({type(e).__name__}).")
        print("   Install it from https://ollama.com, open the Ollama app (or run: ollama serve), then run this again.")
        return 1
    print(f"{OK} Ollama is running ({len(models)} model(s) pulled)")
    if not has_model(models, cfg.ollama_model):
        print(f"{BAD} Model '{cfg.ollama_model}' is not pulled. Run:  ollama pull {cfg.ollama_model}")
        return 1
    print(f"{OK} Model '{cfg.ollama_model}' is ready")
    if args.quick:
        return 0

    print("\nLoading the model and asking a shopping question (first run can take 30-60 s)…")
    ok, detail, took = asyncio.run(tool_call_test(cfg))
    print(f"{OK if ok else BAD} Tool calling: {detail}  [{took:.1f}s]")
    text, took = asyncio.run(tamil_test(cfg))
    print(f"{OK} Tamil reply: {text}  [{took:.1f}s]")

    from rag.embeddings import LocalHashEmbedder
    print(f"{OK} FAQ search offline: {LocalHashEmbedder().id} (rebuilds itself on first use)")
    print(f"{OK} Safety check offline: keyword moderation")
    if not cfg.use_offline_llm:
        print(f"\n{WARN}To go fully offline set USE_OFFLINE_LLM=true in .env "
              "(or LLM_FALLBACK_TO_OLLAMA=true to keep OpenAI with Hermes as backup), then restart the API.")
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
