"""Rappel@5 et scores des questions hors corpus, avec et sans reranker."""
import argparse
import re

import pandas as pd

from src.rag.retriever import Retriever, load_embedder, load_reranker


def is_hit(passage, docs, pattern):
    """Bon passage : un des documents attendus ET le mot attendu dans le texte."""
    return passage["doc"] in docs.split("|") and re.search(pattern, passage["texte"], re.I) is not None


def evaluate(retriever, questions, k=5):
    rows = []
    for q in questions.to_dict("records"):
        found = retriever.search(q["question"], k)
        inside = isinstance(q["docs"], str)
        rows.append({
            "question": q["question"],
            "dans_corpus": inside,
            "trouve": inside and any(is_hit(p, q["docs"], q["mot"]) for p in found),
            "score": found[0]["score"],
            "docs_obtenus": " ".join(p["doc"] for p in found),
        })
    return pd.DataFrame(rows)


def report(name, result):
    inside, outside = result[result.dans_corpus], result[~result.dans_corpus]
    print(f"\n=== {name} ===")
    print(f"Rappel@5 : {inside.trouve.mean():.2f} ({int(inside.trouve.sum())}/{len(inside)})")
    print(f"Scores dans le corpus  : min {inside.score.min():.3f}  médiane {inside.score.median():.3f}")
    print(f"Scores hors du corpus  : max {outside.score.max():.3f}  médiane {outside.score.median():.3f}")
    for row in inside[~inside.trouve].itertuples():
        print("manqué :", row.question, "->", row.docs_obtenus)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--chunks", default="data/chunks.jsonl")
    p.add_argument("--questions", default="corpus/questions_dev.csv")
    a = p.parse_args()
    questions = pd.read_csv(a.questions)
    retriever = Retriever.from_file(a.chunks, load_embedder())
    report("Recherche simple", evaluate(retriever, questions))
    retriever.rerank = load_reranker()
    report("Avec reranker", evaluate(retriever, questions))
