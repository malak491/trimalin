"""Recherche sémantique des passages avec un index FAISS (F6)."""
import json
import math
import re
from collections import Counter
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


def tokens(text):
    """Mots de 3 lettres ou plus, sans le « s » ou « x » du pluriel."""
    return [w.rstrip("sx") for w in re.findall(r"\w{3,}", text.lower())]


class BM25:
    """Recherche par mots-clés : un mot rare dans le corpus pèse plus lourd."""

    def __init__(self, texts, k1=1.5, b=0.75):
        self.docs = [Counter(tokens(t)) for t in texts]
        lengths = [sum(d.values()) for d in self.docs]
        mean = sum(lengths) / len(lengths)
        self.norm = [k1 * (1 - b + b * n / mean) for n in lengths]
        self.k1 = k1
        df = Counter(w for d in self.docs for w in d)
        self.idf = {w: math.log(1 + (len(texts) - n + 0.5) / (n + 0.5)) for w, n in df.items()}

    def top(self, question, n):
        words = set(tokens(question))
        scores = [
            sum(self.idf[w] * d[w] * (self.k1 + 1) / (d[w] + norm) for w in words if w in d)
            for d, norm in zip(self.docs, self.norm)
        ]
        best = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:n]
        return [i for i in best if scores[i] > 0]


class Retriever:
    def __init__(self, chunks, embed, rerank=None, pool=30):
        import faiss
        self.chunks, self.embed = chunks, embed
        self.rerank, self.pool = rerank, pool
        # les deux scores n'ont pas la même échelle : un seuil par méthode
        self.threshold = 0.05 if rerank else 0.80  # valeurs de départ, à régler
        # le modèle e5 attend les préfixes « passage: » et « query: »
        vectors = np.asarray(embed([f"passage: {c['titre']}. {c['texte']}" for c in chunks]), dtype="float32")
        self.index = faiss.IndexFlatIP(vectors.shape[1])  # produit scalaire = cosinus
        self.index.add(vectors)
        self.keywords = BM25([f"{c['titre']} {c['texte']}" for c in chunks])

    @classmethod
    def from_file(cls, path, embed=None, rerank=None):
        lines = Path(path).read_text(encoding="utf-8").splitlines()
        return cls([json.loads(line) for line in lines if line], embed or load_embedder(), rerank)

    def search(self, question, k=5):
        vector = np.asarray(self.embed([f"query: {question}"]), dtype="float32")
        n = max(k, self.pool) if self.rerank else k
        scores, ids = self.index.search(vector, min(n, len(self.chunks)))
        found = [{**self.chunks[i], "score": float(s)} for s, i in zip(scores[0], ids[0])]
        if self.rerank:  # candidats des deux recherches, puis relecture par le reranker
            seen = set(ids[0].tolist())
            found += [{**self.chunks[i]} for i in self.keywords.top(question, self.pool) if i not in seen]
            new = self.rerank([(question, f"{p['titre']}. {p['texte']}") for p in found])
            found = [{**p, "score": float(s)} for p, s in zip(found, new)]
            found.sort(key=lambda p: p["score"], reverse=True)
        return found[:k]
