"""Build the FAQ vector index (ChromaDB) and try a few searches.

    python scripts/build_faq_index.py            # OpenAI embeddings if OPENAI_API_KEY is set
    python scripts/build_faq_index.py --local    # offline keyword embeddings (no API cost)
    python scripts/build_faq_index.py --force    # rebuild even if nothing changed

The index rebuilds itself automatically when docs/faq/*.md, business_rules.yaml or the embedder change.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # noqa: BLE001
    pass

from rag.embeddings import get_embedder  # noqa: E402
from rag.index import FAQIndex  # noqa: E402

SAMPLES = [
    "how long do refunds take",
    "can I exchange for a bigger size",
    "is cash on delivery available",
    "रिफंड कितने दिन में आएगा",          # Hindi: how many days for a refund
    "டெலிவரி எத்தனை நாள் ஆகும்",          # Tamil: how many days for delivery
    "what is the capital of france",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", action="store_true", help="use offline embeddings")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    idx = FAQIndex(embedder=get_embedder("local" if args.local else None))
    info = idx.build(force=args.force)
    state = "built" if info["rebuilt"] else "already up to date"
    print(f"FAQ index {state}: {info['chunks']} passages, embedder {info['embedder']}, stored in {idx.persist_dir}")
    print("\nSample searches:")
    for q in SAMPLES:
        r = idx.search(q, k=1)
        hit = f"{r['results'][0]['source']}  (score {r['results'][0]['score']})" if r["answer_found"] else "no answer -> offer human support"
        print(f"  {q}\n     -> {hit}")
    if args.local or info["embedder"].startswith("local"):
        print("\n(Offline embeddings understand English keywords only - Tamil/Hindi need OpenAI embeddings,\n"
              " or the agent translates the question to English first, which it always does.)")


if __name__ == "__main__":
    main()
