"""Retrieval over the underwriting guidelines (Qdrant, local mode).

Chunking is by clause: each '### <ID> <title>' section is one chunk. Clause
level chunks keep citations precise and make retrieval easy to evaluate,
because every relevant answer maps to a known clause ID.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CLAUSE_RE = re.compile(r"^###\s+([A-Z]{2,3}-\d+\.\d+)\s+(.*)$")
CITE_RE = re.compile(r"\[([A-Z]{2,3}-\d+\.\d+)\]")
FILE_TO_LINE = {
    "general": "general", "cyber": "cyber", "property": "property",
    "marine_cargo": "marine_cargo", "professional_indemnity": "professional_indemnity",
}


@dataclass
class Chunk:
    clause_id: str
    title: str
    line: str
    text: str

    @property
    def rendered(self) -> str:
        return f"[{self.clause_id}] {self.title}: {self.text}"


def load_guidelines(folder: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(folder.glob("*.md")):
        line = FILE_TO_LINE.get(path.stem, path.stem)
        cur: Chunk | None = None
        for raw in path.read_text().splitlines():
            m = CLAUSE_RE.match(raw.strip())
            if m:
                if cur:
                    chunks.append(cur)
                cur = Chunk(m.group(1), m.group(2).strip(), line, "")
            elif cur and raw.strip():
                cur.text = (cur.text + " " + raw.strip()).strip()
        if cur:
            chunks.append(cur)
    return chunks


# ---------------------------------------------------------------- embedders
class SentenceTransformerEmbedder:
    def __init__(self, model: str = "BAAI/bge-small-en-v1.5"):
        from sentence_transformers import SentenceTransformer

        self.name = model
        self.model = SentenceTransformer(model)
        self.dim = self.model.get_sentence_embedding_dimension()

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.model.encode(texts, normalize_embeddings=True))


class HashEmbedder:
    """Dependency free bag of words + bigrams hashing embedder (tests, CI, offline)."""

    def __init__(self, dim: int = 1024):
        self.name, self.dim = f"hash-{dim}", dim

    def _vec(self, text: str) -> np.ndarray:
        toks = re.findall(r"[a-z0-9]+", text.lower())
        feats = toks + [a + "_" + b for a, b in zip(toks, toks[1:])]
        v = np.zeros(self.dim, dtype=np.float32)
        for f in feats:
            h = int(hashlib.md5(f.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0 if (h >> 64) & 1 else -1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._vec(t) for t in texts])


def make_embedder(name: str):
    return HashEmbedder() if name.startswith("hash") else SentenceTransformerEmbedder(name)


# ---------------------------------------------------------------- retriever
class Retriever:
    COLLECTION = "guidelines"

    def __init__(self, chunks: list[Chunk], embedder, qdrant_path: str | None = None):
        from qdrant_client import QdrantClient
        from qdrant_client.models import Distance, PointStruct, VectorParams

        self.embedder = embedder
        self.chunks = chunks
        self.client = QdrantClient(path=qdrant_path) if qdrant_path else QdrantClient(location=":memory:")
        if self.client.collection_exists(self.COLLECTION):
            self.client.delete_collection(self.COLLECTION)
        self.client.create_collection(self.COLLECTION, vectors_config=VectorParams(size=embedder.dim, distance=Distance.COSINE))
        vecs = embedder.embed([c.rendered for c in chunks])
        self.client.upsert(self.COLLECTION, points=[
            PointStruct(id=i, vector=vecs[i].tolist(), payload={
                "clause_id": c.clause_id, "title": c.title, "line": c.line, "text": c.text})
            for i, c in enumerate(chunks)
        ])

    def search(self, query: str, k: int = 4, line: str | None = None) -> list[tuple[Chunk, float]]:
        from qdrant_client.models import FieldCondition, Filter, MatchAny

        flt = None
        if line:  # metadata filter: this line of business plus general rules
            flt = Filter(must=[FieldCondition(key="line", match=MatchAny(any=[line, "general"]))])
        q = self.embedder.embed([query])[0].tolist()
        res = self.client.query_points(self.COLLECTION, query=q, limit=k, query_filter=flt).points
        return [(self.chunks[p.id], float(p.score)) for p in res]


# ---------------------------------------------------------------- grounded Q&A
REFUSAL = "not covered by the guidelines"
_NUM_RE = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*(million|mn|bn|billion|thousand|m\b|k\b)?", re.I)
_MULT = {"million": 1e6, "mn": 1e6, "m": 1e6, "bn": 1e9, "billion": 1e9, "thousand": 1e3, "k": 1e3}


def cited_ids(text: str) -> list[str]:
    return sorted(set(CITE_RE.findall(text)))


def numbers(text: str) -> set[int]:
    """Amounts and counts in a text, normalised (2.5m and 2,500,000 both become 2500000).
    Clause IDs are removed first so [PI-1.1] is not read as a number."""
    text = CITE_RE.sub(" ", text)
    text = re.sub(r"\b[A-Z]{2,3}-\d+\.\d+\b", " ", text)
    out = set()
    for num, unit in _NUM_RE.findall(text):
        try:
            v = float(num.replace(",", ""))
        except ValueError:
            continue
        out.add(round(v * _MULT.get(unit.lower(), 1)))
    return out


def grounding_checks(answer: str, chunks: list[Chunk], retrieved: list[str]) -> dict:
    """Checks a citation check alone misses:
    * invalid: cites a clause that was not retrieved (invented or unsupported)
    * ungrounded: answers without citing anything and without refusing
    * unsupported_numbers: states an amount that appears in none of the cited clauses
      (catches "the limit is 2 million [PI-1.1]" when PI-1.1 says 10,000,000)
    """
    cites = cited_ids(answer)
    refused = REFUSAL in answer.lower()
    by_id = {c.clause_id: c for c in chunks}
    cited_text = " ".join(by_id[c].text for c in cites if c in by_id)
    stated = numbers(answer) - {n for n in numbers(answer) if n < 10}  # ignore small counts like "3 claims"
    return {
        "citations": cites,
        "invalid_citations": [c for c in cites if c not in retrieved],
        "model_refused": refused,
        "ungrounded": not cites and not refused,
        "unsupported_numbers": sorted(n for n in stated if n not in numbers(cited_text)),
    }


def ask(question: str, retriever: Retriever, llm, line: str | None = None, k: int = 4) -> dict:
    """Grounded Q&A with checks and an extractive fallback.

    A small model sometimes refuses even when retrieval found the right clause. Rather than
    return a bare refusal, show the top retrieved clause verbatim, clearly marked for review.
    """
    from .prompts import ASK_SYSTEM

    hits = retriever.search(question, k=k, line=line)
    context = "\n".join(c.rendered for c, _ in hits)
    gen = llm.chat([
        {"role": "system", "content": ASK_SYSTEM},
        {"role": "user", "content": f"Guideline clauses:\n{context}\n\nQuestion: {question}"},
    ], max_tokens=200)
    retrieved = [c.clause_id for c, _ in hits]
    answer = gen.text.strip()
    checks = grounding_checks(answer, retriever.chunks, retrieved)
    fallback = None
    if checks["model_refused"] and hits:
        top = hits[0][0]
        fallback = "extractive"
        answer = (f"The model found no direct answer. The closest guideline clause is shown for review: "
                  f"[{top.clause_id}] {top.title}: {top.text}")
    out = {"answer": answer, "model_answer": gen.text.strip(), "retrieved": retrieved, "fallback": fallback,
           "seconds": round(gen.seconds, 2)}
    out.update(checks)
    if fallback:  # the shown answer now cites the fallback clause
        out["citations"] = cited_ids(answer)
    return out
