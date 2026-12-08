"""Lexical (BM25) retrieval over policy units with HARD metadata filters.

Why BM25 and not vectors here: 24 short forms (234 units), questions name exact insurance terms
("rental", "rideshare", "mold", "collision deductible"). Lexical scoring is exact, explainable and
needs no model download. The synonym table below maps everyday customer words to policy-form words.
The filter is applied in code BEFORE ranking, so an expired 2022 unit can never be returned
unless the caller explicitly asked for edition_year=2022.
"""
from __future__ import annotations

import functools
import json
import math
import os
import re
from collections import Counter

from app.contract import traced_tool
from app.rag.ingest import INDEX_PATH, build_units

SYNONYMS = {
    "rental car": "rental vehicle transportation expenses reimbursement",
    "rent a car": "rental vehicle transportation expenses",
    "car rental": "rental vehicle transportation expenses",
    "tow": "towing roadside", "towed": "towing roadside", "roadside": "towing roadside",
    "uber": "rideshare transportation network", "lyft": "rideshare transportation network",
    "doordash": "rideshare transportation network", "ride share": "rideshare transportation network",
    "windshield": "full glass windshield", "glass": "full glass windshield",
    "comprehensive": "other than collision comprehensive",
    "earthquake": "earth movement", "quake": "earth movement",
    "mold": "fungi mold rot", "mould": "fungi mold rot",
    "sewer": "water back-up sump discharge sewers drains", "backup": "water back-up sump",
    "back up": "water back-up sump", "sump": "water back-up sump discharge",
    "hotel": "additional living expense loss of use", "living expense": "additional living expense",
    "displaced": "additional living expense loss of use",
    "jewelry": "jewelry watches furs", "jewellery": "jewelry watches furs", "ring": "jewelry",
    "watch": "jewelry watches", "hail": "windstorm hail", "wind": "windstorm hail",
    "report": "notice loss duties after loss", "notify": "notice loss duties",
    "deadline": "notice within days", "how long": "within days",
    "retention": "retained limit self-insured retention", "sir": "retained limit self-insured retention",
    "underlying": "minimum underlying liability", "business": "business pursuits",
    "racing": "racing speed contests", "roommate": "roomers boarders", "boarder": "roomers boarders",
    "deductible": "deductible standard", "expire": "form expires", "effective": "form effective",
}
STOP = set("""a an the of to for in on at by is are was be it my i me we our you your do does did what whats
how much many which when where who will would can could should under with and or if this that there policy
form please tell about per any covered cover coverage insurance give gives pay pays get""".split())


def tokenize(text: str) -> list[str]:
    toks = re.findall(r"[a-z0-9$%]+(?:-[a-z]+)?", text.lower())
    out = []
    for t in toks:
        if len(t) > 4 and t.endswith("s") and not t.endswith("ss"):
            t = t[:-1]
        out.append(t)
    return out


def expand(query: str) -> str:
    q = query.lower()
    extra = [v for k, v in SYNONYMS.items() if re.search(rf"\b{re.escape(k)}", q)]
    return query + " " + " ".join(extra)


class Index:
    """BM25 (exact terms) + dense vectors (meaning) over the same units; filters are applied before both."""

    def __init__(self) -> None:
        from app.rag.ingest import VECTORS_PATH, embed_units
        if not INDEX_PATH.exists():
            from app.rag.ingest import main as ingest_main
            ingest_main()
        self.units: list[dict] = json.loads(INDEX_PATH.read_text())
        self.docs = [tokenize(u["index_text"]) for u in self.units]
        self.avgdl = sum(map(len, self.docs)) / len(self.docs)
        df: Counter = Counter()
        for d in self.docs:
            df.update(set(d))
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        self.tfs = [Counter(d) for d in self.docs]
        self.vecs = None
        self.model = None
        if os.getenv("EMBEDDINGS", "on") != "off":
            try:
                import numpy as np
                from fastembed import TextEmbedding
                from app.rag.ingest import EMBED_MODEL
                if not VECTORS_PATH.exists():
                    embed_units(self.units)
                vecs = np.load(VECTORS_PATH)
                if len(vecs) == len(self.units):
                    self.vecs, self.model = vecs, TextEmbedding(EMBED_MODEL)
            except Exception as e:  # noqa: BLE001  no fastembed / no model: BM25-only, still correct
                print(f"dense retrieval disabled ({type(e).__name__}); using BM25 only")

    @property
    def mode(self) -> str:
        return "hybrid_bm25_dense_rrf" if self.vecs is not None else "bm25"

    def score(self, q_tokens: list[str], i: int, k1: float = 1.2, b: float = 0.75) -> float:
        tf, dl = self.tfs[i], len(self.docs[i])
        s = 0.0
        for t in set(q_tokens):
            if t in tf:
                s += self.idf[t] * tf[t] * (k1 + 1) / (tf[t] + k1 * (1 - b + b * dl / self.avgdl))
        return s

    @functools.lru_cache(maxsize=2048)
    def embed_query(self, query: str):
        # bge models expect this instruction on the QUERY side only
        return list(self.model.embed(["Represent this sentence for searching relevant passages: " + query]))[0]


_INDEX: Index | None = None


def get_index() -> Index:
    global _INDEX
    if _INDEX is None:
        _INDEX = Index()
    return _INDEX


def _matches(unit: dict, filters: dict) -> bool:
    for k, v in filters.items():
        if isinstance(v, list):
            if unit.get(k) not in v:
                return False
        elif unit.get(k) != v:
            return False
    return True


RRF_K = 60  # standard Reciprocal Rank Fusion constant


@traced_tool("retrieve")
def retrieve(query: str, filters: dict, top_k: int = 6) -> list[dict]:
    """Hybrid search over policy units. `filters` is the exact metadata filter applied BEFORE ranking, e.g.
    {"state": "CA", "product": "Auto", "is_current": True}. Ranking = RRF(BM25 rank, dense-cosine rank)."""
    idx = get_index()
    cands = [i for i, u in enumerate(idx.units) if _matches(u, filters)]
    if not cands:
        return []
    q_tokens = [t for t in tokenize(expand(query)) if t not in STOP]
    bm25 = {i: idx.score(q_tokens, i) for i in cands}
    dense: dict[int, float] = {}
    if idx.vecs is not None:
        qv = idx.embed_query(query)
        sims = idx.vecs[cands] @ qv
        dense = {i: float(s) for i, s in zip(cands, sims)}
    rrf: dict[int, float] = {i: 0.0 for i in cands}
    for r, i in enumerate(sorted((i for i in cands if bm25[i] > 0), key=lambda i: -bm25[i])):
        rrf[i] += 1 / (RRF_K + r + 1)
    for r, i in enumerate(sorted(dense, key=lambda i: -dense[i])):
        rrf[i] += 1 / (RRF_K + r + 1)
    keep = [i for i in cands if bm25[i] > 0 or dense or "page" in filters]
    keep.sort(key=lambda i: (-rrf[i], -bm25[i]))  # RRF ties (rank 1 in one list each): exact terms win
    return [{"text": idx.units[i]["text"], "source": idx.units[i]["source"], "page": idx.units[i]["page"],
             "section": idx.units[i]["section"], "chunk_id": idx.units[i]["chunk_id"],
             "score": round(bm25[i], 3), "dense": round(dense.get(i, 0.0), 3), "rrf": round(rrf[i], 4),
             "state": idx.units[i]["state"], "product": idx.units[i]["product"],
             "edition_year": idx.units[i]["edition_year"]}
            for i in keep[:top_k]]


__all__ = ["retrieve", "get_index", "build_units"]
