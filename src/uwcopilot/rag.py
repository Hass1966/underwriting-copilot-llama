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
def cited_ids(text: str) -> list[str]:
    return sorted(set(CITE_RE.findall(text)))


def ask(question: str, retriever: Retriever, llm, line: str | None = None, k: int = 4) -> dict:
    from .prompts import ASK_SYSTEM

    hits = retriever.search(question, k=k, line=line)
    context = "\n".join(c.rendered for c, _ in hits)
    gen = llm.chat([
        {"role": "system", "content": ASK_SYSTEM},
        {"role": "user", "content": f"Guideline clauses:\n{context}\n\nQuestion: {question}"},
    ], max_tokens=200)
    retrieved = [c.clause_id for c, _ in hits]
    cites = cited_ids(gen.text)
    return {
        "answer": gen.text.strip(),
        "retrieved": retrieved,
        "citations": cites,
        "invalid_citations": [c for c in cites if c not in retrieved],  # hallucinated IDs
        "seconds": round(gen.seconds, 2),
    }
