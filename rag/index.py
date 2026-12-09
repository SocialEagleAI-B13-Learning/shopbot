"""FAQ vector index in ChromaDB.

    index = FAQIndex()            # data/chroma, embedder from EMBEDDINGS_PROVIDER
    index.ensure_built()          # (re)builds only when docs, rules or embedder changed
    index.search("how long do refunds take?")
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

from app.config import ROOT_DIR, settings
from app.i18n import to_english
from rag.documents import Chunk, fingerprint, load_chunks
from rag.embeddings import Embedder, get_embedder

log = logging.getLogger("shopbot.rag")
COLLECTION = "shopbot_faq"


class FAQIndex:
    def __init__(self, persist_dir: Path | str | None = None, embedder: Embedder | None = None,
                 faq_dir: Path | str | None = None, collection: str = COLLECTION):
        import chromadb
        from chromadb.config import Settings as ChromaSettings

        env_dir = os.getenv("CHROMA_DIR")
        path = Path(persist_dir or env_dir or settings.chroma_dir)
        self.persist_dir = path if path.is_absolute() else ROOT_DIR / path
        self.faq_dir = Path(faq_dir or settings.faq_dir)
        self.embedder = embedder or get_embedder()
        self.collection_name = collection
        self.client = chromadb.PersistentClient(path=str(self.persist_dir),
                                                settings=ChromaSettings(anonymized_telemetry=False))
        self._collection = None

    # ------------------------------------------------------------------ build
    def _get(self):
        if self._collection is None:
            self._collection = self.client.get_or_create_collection(
                self.collection_name, metadata={"hnsw:space": "cosine"}, embedding_function=None)
        return self._collection

    def is_current(self, chunks: list[Chunk] | None = None) -> bool:
        chunks = chunks if chunks is not None else load_chunks(self.faq_dir)
        meta = self._get().metadata or {}
        return meta.get("fingerprint") == fingerprint(chunks, self.embedder.id) and self._get().count() == len(chunks)

    def build(self, force: bool = False) -> dict:
        chunks = load_chunks(self.faq_dir)
        if not force and self.is_current(chunks):
            return {"rebuilt": False, "chunks": len(chunks), "embedder": self.embedder.id}
        try:
            self.client.delete_collection(self.collection_name)
        except Exception:  # noqa: BLE001 - did not exist
            pass
        self._collection = self.client.create_collection(
            self.collection_name, embedding_function=None,
            metadata={"hnsw:space": "cosine", "fingerprint": fingerprint(chunks, self.embedder.id),
                      "embedder": self.embedder.id})
        vectors = self.embedder.embed([c.text for c in chunks])
        self._collection.add(ids=[c.id for c in chunks], documents=[c.text for c in chunks], embeddings=vectors,
                             metadatas=[{"doc": c.doc, "title": c.title, "section": c.section} for c in chunks])
        log.info("FAQ index built: %d chunks with %s", len(chunks), self.embedder.id)
        return {"rebuilt": True, "chunks": len(chunks), "embedder": self.embedder.id,
                "docs": len({c.doc for c in chunks})}

    def ensure_built(self) -> dict:
        return self.build(force=False)

    # ------------------------------------------------------------------ search
    def search(self, query: str, k: int = 3, min_score: float | None = None) -> dict:
        query = str(query).strip()
        if not query:
            return {"ok": False, "error": "empty_query", "message": "Please type a question."}
        col = self._get()
        if col.count() == 0:
            self.ensure_built()
            col = self._get()
        threshold = self.embedder.min_score if min_score is None else min_score
        # add the English meaning of Tamil / Hindi words so the English FAQ matches (works offline too)
        res = col.query(query_embeddings=self.embedder.embed([to_english(query)]), n_results=max(1, min(k, 8)),
                        include=["documents", "metadatas", "distances"])
        results = []
        for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
            score = round(1 - dist, 3)
            if score >= threshold:
                results.append({"text": doc, "title": meta["title"], "section": meta["section"], "doc": meta["doc"],
                                "source": f"{meta['title']} > {meta['section']}", "score": score})
        found = bool(results)
        return {"ok": True, "query": query, "answer_found": found, "results": results,
                "sources": [r["source"] for r in results],
                "message": "" if found else "No FAQ answer matches this question. Offer to connect the customer "
                                            "with the support team instead of guessing."}
