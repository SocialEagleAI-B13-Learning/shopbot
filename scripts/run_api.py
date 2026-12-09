"""Start the ShopBot API on http://localhost:8100  (docs: http://localhost:8100/docs)

    python scripts/run_api.py             # auto-reload while you edit code
    python scripts/run_api.py --prod      # no reload, 0.0.0.0 (for the VPS / Docker)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prod", action="store_true")
    ap.add_argument("--port", type=int, default=8100)
    args = ap.parse_args()

    from app.config import settings
    if not settings.store_excel_path.exists():
        print("store.xlsx not found - run first:  python scripts/seed_store.py")
        raise SystemExit(1)
    if not settings.admin_api_key:
        print("Note: ADMIN_API_KEY is empty in .env - support-team endpoints (/admin/...) are disabled.")

    import uvicorn
    host = "0.0.0.0" if args.prod else "127.0.0.1"
    print(f"ShopBot API starting on http://localhost:{args.port}  (docs: http://localhost:{args.port}/docs)")
    uvicorn.run("api.main:app", host=host, port=args.port, reload=not args.prod,
                reload_dirs=[str(ROOT / d) for d in ("api", "agents", "app", "mcp_server", "guardrails", "rag")]
                if not args.prod else None, log_level="info")


if __name__ == "__main__":
    main()
