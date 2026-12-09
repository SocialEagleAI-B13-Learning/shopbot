"""Text -> vector. Two embedders with the same interface:

  OpenAIEmbedder     text-embedding-3-small - real semantic search (multilingual). Default with an API key.
  LocalHashEmbedder  keyword "feature hashing" - no network, no cost. Used by tests and offline mode.
"""
from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol

from app.config import settings


class Embedder(Protocol):
    id: str            # stored with the index; a different embedder triggers a rebuild
    min_score: float   # below this similarity a result is "not relevant"

    def embed(self, texts: list[str]) -> list[list[float]]: ...


# ----------------------------------------------------------------------------- local
_SYNONYMS = {
    "refund": "refund", "refunds": "refund", "money": "refund", "reimburse": "refund",
    "deliver": "delivery", "delivered": "delivery", "deliveries": "delivery", "shipping": "delivery",
    "ship": "delivery", "shipped": "delivery", "courier": "delivery", "arrive": "delivery", "reach": "delivery",
    "cancel": "cancel", "cancelled": "cancel", "cancellation": "cancel", "canceled": "cancel",
    "return": "return", "returns": "return", "returned": "return", "exchange": "exchange", "swap": "exchange",
    "pay": "payment", "paying": "payment", "payment": "payment", "payments": "payment", "upi": "payment",
    "cod": "cod", "cash": "cod", "card": "card", "cards": "card", "size": "size", "sizes": "size", "fit": "size",
    "human": "agent", "person": "agent", "agent": "agent", "executive": "agent", "care": "agent",
    "wash": "wash", "washing": "wash", "clean": "wash", "track": "track", "tracking": "track", "where": "track",
    "cost": "fee", "charge": "fee", "charges": "fee", "fee": "fee", "fees": "fee", "price": "fee",
    "damaged": "damaged", "broken": "damaged", "defective": "damaged", "torn": "damaged", "wrong": "damaged",
    "otp": "otp", "cvv": "otp", "password": "otp", "pin": "otp",
}
_STOP = {"a", "an", "the", "is", "are", "do", "does", "i", "my", "me", "you", "your", "can", "how", "what",
         "to", "of", "for", "in", "on", "it", "and", "or", "if", "be", "will", "with", "we", "our", "this",
         "that", "at", "by", "from", "as", "am", "have", "has", "get", "much", "long", "when", "which"}


def _stem(w: str) -> str:
    """Tiny stemmer: included/include/includes -> includ, washing -> wash, sizes -> size."""
    for suffix in ("ing", "ed", "es", "s", "e"):
        if len(w) > 4 and w.endswith(suffix) and not w.endswith("ss"):
            return w[: -len(suffix)]
    return w


def _terms(text: str) -> list[str]:
    words = []
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        if w in _STOP:
            continue
        w = _stem(_SYNONYMS.get(w, w))
        words.append(w)
    return words + [f"{a}_{b}" for a, b in zip(words, words[1:])]


class LocalHashEmbedder:
    """Bag-of-words + bigrams hashed into a fixed-size vector. Works offline; good for keyword questions."""
    min_score = 0.17   # measured: relevant >= 0.20, off-topic <= 0.13

    def __init__(self, dim: int = 4096):
        self.dim = dim
        self.id = f"local-hash-{dim}"

    def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for text in texts:
            vec = [0.0] * self.dim
            for t in _terms(text):
                h = int(hashlib.md5(t.encode()).hexdigest(), 16)
                vec[h % self.dim] += 1.0 if (h >> 64) & 1 else -1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            out.append([v / norm for v in vec])
        return out


# ----------------------------------------------------------------------------- openai
class OpenAIEmbedder:
    min_score = 0.30

    def __init__(self, model: str | None = None, api_key: str | None = None):
        from openai import OpenAI
        self.model = model or settings.embedding_model
        self.id = f"openai-{self.model}"
        self._client = OpenAI(api_key=api_key or settings.openai_api_key, timeout=30, max_retries=2)

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), 100):
            resp = self._client.embeddings.create(model=self.model, input=texts[i:i + 100])
            vectors += [d.embedding for d in resp.data]
        return vectors


def get_embedder(provider: str | None = None) -> Embedder:
    """EMBEDDINGS_PROVIDER: auto (OpenAI if a key is set and not offline, else local), openai, local."""
    import os
    provider = (provider or os.getenv("EMBEDDINGS_PROVIDER") or "auto").lower()
    key = os.getenv("OPENAI_API_KEY", "").strip() or settings.openai_api_key
    offline = os.getenv("USE_OFFLINE_LLM", "").strip().lower() in {"1", "true", "yes", "on"}
    if provider == "local" or (provider == "auto" and (not key or offline)):
        return LocalHashEmbedder()
    if provider in {"openai", "auto"}:
        return OpenAIEmbedder(api_key=key)
    raise ValueError(f"Unknown EMBEDDINGS_PROVIDER {provider!r} (use auto, openai or local)")
