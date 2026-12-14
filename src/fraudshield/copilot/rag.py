"""Retrieval over the fraud-ops knowledge base (``knowledge/*.md``).

Each markdown file is split into chunks at its ``## `` headings. A chunk's id is
``<file stem>#<heading slug>`` (e.g. ``escalation_policy#decision-matrix``) and is what reports
cite. Ranking is Okapi BM25 over unigrams + bigrams, built locally with numpy and
scikit-learn's tokenizer: no embedding model, no network, deterministic results.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

BM25_K1 = 1.5
BM25_B = 0.75


@dataclass(frozen=True)
class Chunk:
    id: str
    doc: str
    doc_title: str
    section: str
    text: str

    def to_dict(self, score: float | None = None, max_chars: int | None = None) -> dict[str, Any]:
        text = self.text if max_chars is None else self.text[:max_chars]
        out: dict[str, Any] = {
            "id": self.id,
            "document": self.doc_title,
            "section": self.section,
            "text": text,
        }
        if score is not None:
            out["score"] = round(score, 3)
        return out


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def _strip_disclaimer(lines: list[str]) -> list[str]:
    return [ln for ln in lines if not ln.startswith(">")]


def chunk_markdown(path: Path) -> list[Chunk]:
    """Split one document into ``## `` sections (text before the first one is dropped)."""
    lines = path.read_text(encoding="utf-8").splitlines()
    title = next((ln[2:].strip() for ln in lines if ln.startswith("# ")), path.stem)
    chunks: list[Chunk] = []
    section: str | None = None
    body: list[str] = []

    def flush() -> None:
        if section is not None:
            text = " ".join(" ".join(_strip_disclaimer(body)).split())
            if text:
                chunks.append(
                    Chunk(f"{path.stem}#{slugify(section)}", path.stem, title, section, text)
                )

    for line in lines:
        if line.startswith("## "):
            flush()
            section, body = line[3:].strip(), []
        elif section is not None:
            body.append(line)
    flush()
    return chunks


class KnowledgeBase:
    """BM25 index over the knowledge-base chunks."""

    def __init__(self, chunks: list[Chunk]) -> None:
        if not chunks:
            raise ValueError("knowledge base is empty")
        from sklearn.feature_extraction.text import CountVectorizer

        self.chunks = chunks
        self._by_id = {c.id: c for c in chunks}
        self._vectorizer = CountVectorizer(
            ngram_range=(1, 2), stop_words="english", token_pattern=r"(?u)\b[\w_]+\b"
        )
        docs = [f"{c.doc_title} {c.section} {c.section} {c.text}" for c in chunks]
        tf = self._vectorizer.fit_transform(docs).tocsc().astype(float)
        n_docs = tf.shape[0]
        doc_len = np.asarray(tf.sum(axis=1)).ravel()
        df = np.diff(tf.indptr)  # documents containing each term (CSC column nnz)
        self._idf = np.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
        avg_len = doc_len.mean()
        # Pre-compute the BM25 term weights per (doc, term).
        tf = tf.tocsr()
        rows = np.repeat(np.arange(n_docs), np.diff(tf.indptr))
        norm = BM25_K1 * (1.0 - BM25_B + BM25_B * doc_len[rows] / avg_len)
        tf.data = tf.data * (BM25_K1 + 1.0) / (tf.data + norm)
        self._weights = tf

    @classmethod
    def from_dir(cls, directory: str | Path) -> KnowledgeBase:
        paths = sorted(Path(directory).glob("*.md"))
        return cls([c for p in paths for c in chunk_markdown(p)])

    def __contains__(self, chunk_id: object) -> bool:
        return chunk_id in self._by_id

    def get(self, chunk_id: str) -> Chunk | None:
        return self._by_id.get(chunk_id)

    @property
    def documents(self) -> list[str]:
        return sorted({c.doc for c in self.chunks})

    def search(self, query: str, top_k: int = 3) -> list[tuple[Chunk, float]]:
        """Top-k chunks by BM25 score (chunks with score 0 are not returned)."""
        q = self._vectorizer.transform([query])
        q.data[:] = 1.0  # binary query terms
        scores = np.asarray((self._weights @ (q.multiply(self._idf)).T).todense()).ravel()
        order = np.argsort(-scores, kind="stable")[: max(top_k, 0)]
        return [(self.chunks[i], float(scores[i])) for i in order if scores[i] > 0]

    def catalog(self) -> str:
        """One line per chunk: id and section title (for the system prompt)."""
        return "\n".join(f"- {c.id}: {c.doc_title} / {c.section}" for c in self.chunks)

    def full_text(self) -> str:
        """Every chunk with its id (the cached knowledge block of the Claude system prompt)."""
        return "\n\n".join(f"[{c.id}] {c.doc_title} / {c.section}\n{c.text}" for c in self.chunks)
