import os
import numpy as np
import json
import re

from rank_bm25 import BM25Okapi


def load_chunks(path="data/chunks.jsonl"):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25Retriever:
    def __init__(self, chunks):
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])

    def search(self, query, k=10):
        scores = self.bm25.get_scores(tokenize(query))
        top = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [self.chunks[i] for i in top]

class DenseRetriever:
    def __init__(self, chunks, model_name="BAAI/bge-small-en-v1.5",
                 cache="data/embeddings.npy"):
        from sentence_transformers import SentenceTransformer
        self.chunks = chunks
        self.model = SentenceTransformer(model_name)
        if os.path.exists(cache):
            self.emb = np.load(cache)
        else:
            self.emb = self.model.encode(
                [c["text"] for c in chunks],
                normalize_embeddings=True,
                batch_size=32,
                show_progress_bar=True,
            )
            np.save(cache, self.emb)
        assert len(self.emb) == len(chunks), "Delete data/embeddings.npy and rerun"

    def search(self, query, k=10):
        prefix = "Represent this sentence for searching relevant passages: "
        q = self.model.encode([prefix + query], normalize_embeddings=True)[0]
        scores = self.emb @ q
        top = np.argsort(-scores)[:k]
        return [self.chunks[i] for i in top]

class HybridRetriever:
    def __init__(self, retrievers, pool=50, rrf_k=60):
        self.retrievers = retrievers
        self.pool = pool
        self.rrf_k = rrf_k

    def search(self, query, k=10):
        scores = {}
        by_id = {}
        for r in self.retrievers:
            for rank, chunk in enumerate(r.search(query, self.pool), start=1):
                cid = chunk["chunk_id"]
                by_id[cid] = chunk
                scores[cid] = scores.get(cid, 0) + 1 / (self.rrf_k + rank)
        top = sorted(scores, key=scores.get, reverse=True)[:k]
        return [by_id[cid] for cid in top]

class RerankRetriever:
    def __init__(self, base, model_name="BAAI/bge-reranker-base", pool=30):
        from sentence_transformers import CrossEncoder
        self.base = base
        self.model = CrossEncoder(model_name)
        self.pool = pool

    def search(self, query, k=10):
        candidates = self.base.search(query, self.pool)
        scores = self.model.predict([(query, c["text"]) for c in candidates])
        order = np.argsort(-scores)[:k]
        return [candidates[i] for i in order]

def build_pipeline(chunks):
    bm25 = BM25Retriever(chunks)
    dense = DenseRetriever(chunks)
    return RerankRetriever(HybridRetriever([bm25, dense]))