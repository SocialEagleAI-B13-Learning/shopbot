"""Load FAQ markdown, fill in {{placeholders}} from business_rules.yaml, and split into chunks.

Placeholders keep the FAQ and the order logic in sync:
    {{returns.return_window_days}}             -> 7
    {{shipping.free_shipping_threshold|money}} -> ₹999
    {{shipping.metro_cities|join}}             -> Chennai, Bengaluru, ...
    {{shipping.delivery_days.metro|range}}     -> 2-3
    {{returns.condition|lower}}                -> unused, unwashed, ...
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.config import rules as RULES
from app.config import settings

PLACEHOLDER = re.compile(r"\{\{\s*([a-zA-Z0-9_.]+)\s*(?:\|\s*([a-z]+))?\s*\}\}")


@dataclass(frozen=True)
class Chunk:
    id: str           # "returns-exchanges::what-is-your-return-policy"
    doc: str          # "returns-exchanges"
    title: str        # "Returns and Exchanges"
    section: str      # "What is your return policy?"
    text: str         # what gets embedded and shown to the LLM

    @property
    def source(self) -> str:
        return f"{self.title} > {self.section}"


def _lookup(path: str, rules: dict) -> Any:
    value: Any = rules
    for part in path.split("."):
        if not isinstance(value, dict) or part not in value:
            raise KeyError(f"Unknown placeholder '{path}'")
        value = value[part]
    return value


def _apply(value: Any, flt: str | None) -> str:
    if flt is None:
        return str(value)
    if flt == "join":
        return ", ".join(str(v) for v in value)
    if flt == "range":
        return f"{value[0]}-{value[1]}"
    if flt == "money":
        return f"{RULES['store']['currency_symbol']}{int(value):,}"
    if flt == "lower":
        return str(value)[:1].lower() + str(value)[1:]
    raise ValueError(f"Unknown filter '|{flt}'")


def render(text: str, rules: dict | None = None) -> str:
    rules = rules or RULES
    return PLACEHOLDER.sub(lambda m: _apply(_lookup(m.group(1), rules), m.group(2)), text)


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:80]


def chunk_markdown(doc: str, markdown: str) -> list[Chunk]:
    """One chunk per '### question' section, prefixed with the document title for context."""
    title_match = re.search(r"^#\s+(.+)$", markdown, re.M)
    title = title_match.group(1).strip() if title_match else doc
    chunks = []
    for part in re.split(r"^###\s+", markdown, flags=re.M)[1:]:
        question, _, answer = part.partition("\n")
        question, answer = question.strip(), answer.strip()
        if not answer:
            continue
        chunks.append(Chunk(id=f"{doc}::{_slug(question)}", doc=doc, title=title, section=question,
                            text=f"{title} - {question}\n{answer}"))
    return chunks


def load_chunks(faq_dir: Path | str | None = None, rules: dict | None = None) -> list[Chunk]:
    faq_dir = Path(faq_dir or settings.faq_dir)
    chunks: list[Chunk] = []
    for path in sorted(faq_dir.glob("*.md")):
        chunks += chunk_markdown(path.stem, render(path.read_text(encoding="utf-8"), rules))
    ids = [c.id for c in chunks]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(f"Duplicate FAQ questions: {sorted(dupes)}")
    return chunks


def fingerprint(chunks: list[Chunk], embedder_id: str) -> str:
    h = hashlib.sha256(embedder_id.encode())
    for c in chunks:
        h.update(c.id.encode())
        h.update(c.text.encode())
    return h.hexdigest()[:16]
