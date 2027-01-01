"""Recherche sémantique des passages avec un index FAISS (F6)."""
import json
from pathlib import Path

import numpy as np

EMBEDDER = "intfloat/multilingual-e5-small"
RERANKER = "BAAI/bge-reranker-v2-m3"


def load_embedder():
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(EMBEDDER)
    return lambda texts: model.encode(texts, normalize_embeddings=True, show_progress_bar=False)


def load_reranker():
    from sentence_transformers import CrossEncoder
    model = CrossEncoder(RERANKER, max_length=512)
    return lambda pairs: model.predict(pairs, show_progress_bar=False)


class Retriever:
    def __init__(self, chunks, embed, rerank=None, pool=30):
        import faiss
        self.chunks, self.embed = chunks, embed
        self.rerank, self.pool = rerank, pool
        # les deux scores n'ont pas la même échelle : un seuil par méthode
        self.threshold = 0.30 if rerank else 0.80  # valeurs de départ, à régler
        # le modèle e5 attend les préfixes « passage: » et « query: »
        vectors = np.asarray(embed([f"passage: {c['titre']}. {c['texte']}" for c in chunks]), dtype="float32")
        self.index = faiss.IndexFlatIP(vectors.shape[1])  # produit scalaire = cosinus
        self.index.add(vectors)

    @classmethod
    def from_file(cls, path, embed=None, rerank=None):
        lines = Path(path).read_text(encoding="utf-8").splitlines()
        return cls([json.loads(line) for line in lines if line], embed or load_embedder(), rerank)

    def search(self, question, k=5):
        vector = np.asarray(self.embed([f"query: {question}"]), dtype="float32")
        n = max(k, self.pool) if self.rerank else k
        scores, ids = self.index.search(vector, min(n, len(self.chunks)))
        found = [{**self.chunks[i], "score": float(s)} for s, i in zip(scores[0], ids[0])]
        if self.rerank:  # le reranker relit chaque couple question / passage
            new = self.rerank([(question, f"{p['titre']}. {p['texte']}") for p in found])
            found = [{**p, "score": float(s)} for p, s in zip(found, new)]
            found.sort(key=lambda p: p["score"], reverse=True)
        return found[:k]
