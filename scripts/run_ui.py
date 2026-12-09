"""Start the ShopBot web app on http://localhost:8601  (the API must be running on 8100).

    python scripts/run_ui.py
    python scripts/run_ui.py --prod      # 0.0.0.0, no file watching (VPS / Docker)
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prod", action="store_true")
    ap.add_argument("--port", type=int, default=8601)
    args = ap.parse_args()

    from ui.api_client import ShopBotAPI, default_base_url
    try:
        ShopBotAPI(timeout=3).health()
        print(f"API reachable at {default_base_url()} ✅")
    except Exception:  # noqa: BLE001
        print(f"⚠️  API not reachable at {default_base_url()} - start it in another terminal: python scripts/run_api.py")

    cmd = [sys.executable, "-m", "streamlit", "run", str(ROOT / "ui" / "app.py"),
           "--server.port", str(args.port), "--browser.gatherUsageStats", "false",
           "--client.toolbarMode", "minimal",
           "--theme.primaryColor", "#C2410C", "--theme.base", "light"]
    if args.prod:
        cmd += ["--server.address", "0.0.0.0", "--server.headless", "true", "--server.fileWatcherType", "none"]
    print(f"ShopBot web app on http://localhost:{args.port}")
    raise SystemExit(subprocess.call(cmd, cwd=str(ROOT)))


if __name__ == "__main__":
    main()
