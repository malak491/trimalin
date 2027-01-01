"""Vérifie que chaque passage attendu existe dans le corpus, sans lancer la recherche."""
import argparse
import json
import re

import pandas as pd


def missing(questions, chunks):
    """Questions dont aucun passage des documents attendus ne contient le mot attendu."""
    bad = []
    for q in questions.to_dict("records"):
        docs = q["docs"].split("|")
        found = [c["doc"] for c in chunks if re.search(q["mot"], c["texte"], re.I)]
        if not any(d in docs for d in found):
            bad.append((q["question"], sorted(set(found))))
    return bad


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--chunks", default="data/chunks.jsonl")
    p.add_argument("--questions", default="corpus/questions_test.csv")
    a = p.parse_args()
    with open(a.chunks, encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f]
    questions = pd.read_csv(a.questions)
    bad = missing(questions, chunks)
    for question, docs in bad:
        print("à corriger :", question, "| mot trouvé seulement dans :", docs or "aucun document")
    print(f"{len(questions) - len(bad)}/{len(questions)} questions ont un passage attendu dans le corpus")


if __name__ == "__main__":
    main()
