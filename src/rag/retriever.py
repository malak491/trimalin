"""Recherche sémantique des passages avec un index FAISS (F6)."""
import json
from pathlib import Path

import numpy as np

EMBEDDER = "intfloat/multilingual-e5-small"


def load_embedder():
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(EMBEDDER)
    return lambda texts: model.encode(texts, normalize_embeddings=True, show_progress_bar=False)


class Retriever:
    def __init__(self, chunks, embed):
        import faiss
        self.chunks, self.embed = chunks, embed
        # le modèle e5 attend les préfixes « passage: » et « query: »
        vectors = np.asarray(embed([f"passage: {c['titre']}. {c['texte']}" for c in chunks]), dtype="float32")
        self.index = faiss.IndexFlatIP(vectors.shape[1])  # produit scalaire = cosinus
        self.index.add(vectors)

    @classmethod
    def from_file(cls, path, embed=None):
        lines = Path(path).read_text(encoding="utf-8").splitlines()
        return cls([json.loads(line) for line in lines if line], embed or load_embedder())

    def search(self, question, k=5):
        vector = np.asarray(self.embed([f"query: {question}"]), dtype="float32")
        scores, ids = self.index.search(vector, min(k, len(self.chunks)))
        return [{**self.chunks[i], "score": float(s)} for s, i in zip(scores[0], ids[0])]
