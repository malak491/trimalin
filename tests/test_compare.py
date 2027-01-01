import pandas as pd
import pytest

from src.rag.compare import read_annotations, run, summarize
from src.rag.prompts import NOT_FOUND


class FakeRetriever:
    threshold, calls = 0.05, 0

    def search(self, question, k):
        self.calls += 1
        score = 0.9 if "canette" in question else 0.0
        return [{"score": score, "texte": "Bac de tri.", "titre": "t", "organisme": "o",
                 "date": "d", "repere": "r", "lien": "l"}]


QUESTIONS = pd.DataFrame({"question": ["canette ?", "riz ?"], "attendu": ["bac de tri", NOT_FOUND]})


def test_same_passages_for_each_strategy():
    retriever = FakeRetriever()
    table = run(retriever, lambda m: "Bac de tri [1].", QUESTIONS)
    assert len(table) == 6 and retriever.calls == 2


def test_summary_after_annotation(tmp_path):
    table = run(FakeRetriever(), lambda m: "Bac de tri [1].", QUESTIONS).assign(correct=1, fidele=1)
    table.to_csv(tmp_path / "a.csv", index=False, sep=";", encoding="cp1252")
    result = summarize(read_annotations(tmp_path / "a.csv"))
    assert (result["refus hors corpus"] == 1).all() and (result["refus à tort"] == 0).all()


def test_summary_refuses_empty_cells():
    table = run(FakeRetriever(), lambda m: "x", QUESTIONS)
    table[["correct", "fidele"]] = float("nan")
    with pytest.raises(ValueError):
        summarize(table)
