"""Hybrid retrieval: dense vectors (meaning) + BM25 (exact words), merged with Reciprocal Rank Fusion."""
import json
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

from . import config
from .embeddings import Embedder


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


class HybridRetriever:
    def __init__(self, index_dir=config.INDEX_DIR):
        import chromadb
        index_dir = Path(index_dir)
        if not (index_dir / "chunks.json").exists():
            raise FileNotFoundError("Index not found. Run: python -m src.ingest")
        self.chunks = json.loads((index_dir / "chunks.json").read_text())
        self.by_id = {c["id"]: c for c in self.chunks}
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks])
        self.embedder = Embedder(index_dir=index_dir)
        self.col = chromadb.PersistentClient(path=str(index_dir / "chroma")).get_collection(
            "knowledge_base", embedding_function=None)

    @property
    def sources(self):
        return sorted({c["source"] for c in self.chunks})

    @property
    def courses(self):
        return sorted({c["course"] for c in self.chunks})

    def dense(self, query, n, course=None):
        res = self.col.query(query_embeddings=[self.embedder.embed_query(query)], n_results=n,
                             where={"course": course} if course else None)
        return [(cid, 1 - d) for cid, d in zip(res["ids"][0], res["distances"][0])]

    def keyword(self, query, n, course=None):
        scores = self.bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [(self.chunks[i]["id"], float(scores[i])) for i in order
                if scores[i] > 0 and (course is None or self.chunks[i]["course"] == course)][:n]

    def mentioned_courses(self, question):
        return [c for c in self.courses if c.lower() in question.lower()]

    def search(self, query, k=config.TOP_K, course=None, rrf_k=60):
        """Hybrid search. A question naming two or more courses is split into one search per course
        and the results are interleaved, so every course gets its share of the top-k."""
        if course not in self.courses:
            named = self.mentioned_courses(query)
            if len(named) >= 2:
                per = [self._search_one(query, k, c, rrf_k) for c in named]
                merged, seen = [], set()
                for rank in range(k):
                    for hits in per:
                        if rank < len(hits) and hits[rank]["id"] not in seen:
                            merged.append(hits[rank]); seen.add(hits[rank]["id"])
                return merged[:max(k, 2 * len(named))]
            course = named[0] if named else None
        return self._search_one(query, k, course, rrf_k)

    def _search_one(self, query, k, course, rrf_k):
        """Each ranked list votes 1/(60 + rank) for its chunks; the highest total wins."""
        dense, sparse = self.dense(query, k * 3, course), self.keyword(query, k * 3, course)
        fused = {}
        for ranked in (dense, sparse):
            for rank, (cid, _) in enumerate(ranked):
                fused[cid] = fused.get(cid, 0) + 1 / (rrf_k + rank + 1)
        sim = dict(dense)
        return [{**self.by_id[cid], "rrf_score": round(s, 4), "similarity": round(sim.get(cid, 0.0), 3)}
                for cid, s in sorted(fused.items(), key=lambda x: x[1], reverse=True)[:k]]
