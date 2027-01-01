"""Compare les 3 stratégies de prompt sur les mêmes questions et les mêmes passages."""
import argparse
import time
from pathlib import Path

import pandas as pd

from src.rag.answer import answer, load_llm
from src.rag.prompts import NOT_FOUND, STRATEGIES
from src.rag.retriever import Retriever, load_embedder, load_reranker


class Cached:
    """Une seule recherche par question : les 3 stratégies reçoivent les mêmes passages."""

    def __init__(self, retriever):
        self.retriever, self.threshold, self.memory = retriever, retriever.threshold, {}

    def search(self, question, k):
        if (question, k) not in self.memory:
            self.memory[question, k] = self.retriever.search(question, k)
        return self.memory[question, k]


def run(retriever, generate, questions):
    cached, rows = Cached(retriever), []
    for q in questions.to_dict("records"):
        cached.search(q["question"], 3)  # hors du temps mesuré
        for strategy in STRATEGIES:
            start = time.time()
            result = answer(q["question"], cached, generate, strategy)
            rows.append({
                "question": q["question"], "attendu": q["attendu"], "strategie": strategy,
                "reponse": result["answer"], "secondes": round(time.time() - start, 2),
                "correct": "", "fidele": "",  # à remplir à la main : 1 ou 0
                "extraits": " || ".join(p["texte"] for p in result["passages"]),
            })
    return pd.DataFrame(rows)


def read_annotations(path):
    """Accepte le fichier tel qu'Excel l'enregistre (UTF-8 ou Windows)."""
    try:
        return pd.read_csv(path, sep=";", encoding="utf-8-sig")
    except UnicodeDecodeError:
        return pd.read_csv(path, sep=";", encoding="cp1252")


def summarize(table):
    if table[["correct", "fidele"]].isna().any().any():
        raise ValueError("Des cases « correct » ou « fidele » sont vides.")
    t = table.assign(mots=table["reponse"].str.split().str.len(),
                     refus=table["reponse"].str.strip() == NOT_FOUND)
    out = t.attendu == NOT_FOUND
    return pd.DataFrame({
        "correct": t.groupby("strategie").correct.mean(),
        "fidele (réponses données)": t[~t.refus].groupby("strategie").fidele.mean(),
        "refus hors corpus": t[out].groupby("strategie").refus.mean(),
        "refus à tort": t[~out].groupby("strategie").refus.mean(),
        "mots": t.groupby("strategie").mots.mean(),
        "secondes": t.groupby("strategie").secondes.mean(),
    }).round(2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--chunks", default="data/chunks.jsonl")
    p.add_argument("--questions", default="corpus/questions_prompts.csv")
    p.add_argument("--out", default="outputs/prompts_reponses.csv")
    p.add_argument("--summary", help="fichier annoté à résumer")
    a = p.parse_args()
    if a.summary:
        table = summarize(read_annotations(a.summary))
        table.to_csv(Path(a.summary).with_name("prompts_comparaison.csv"))
        print(table.to_string())
        return
    retriever = Retriever.from_file(a.chunks, load_embedder(), load_reranker())
    table = run(retriever, load_llm(), pd.read_csv(a.questions))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(a.out, index=False, sep=";", encoding="utf-8-sig")
    print(f"{len(table)} réponses dans {a.out}")


if __name__ == "__main__":
    main()
