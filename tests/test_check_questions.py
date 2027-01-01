import pandas as pd

from src.rag.check_questions import missing


def test_missing_label_is_reported():
    chunks = [{"doc": "D01", "texte": "Les canettes vont au tri."}]
    q = pd.DataFrame({"question": ["a", "b"], "docs": ["D01", "D02"], "mot": ["canette", "canette"]})
    assert missing(q, chunks) == [("b", ["D01"])]
