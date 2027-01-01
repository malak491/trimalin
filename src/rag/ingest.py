"""Télécharge les documents de l'inventaire et les découpe en passages (F6, C6)."""
import argparse
import io
import json
import urllib.request
from pathlib import Path

import pandas as pd


def download(url):
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (TriMalin, projet étudiant)"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def extract(data):
    """Liste de (repère, texte) : une entrée par page (PDF) ou par section (HTML)."""
    if data[:5] == b"%PDF-":
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(data))
        return [(f"page {n}", page.extract_text() or "") for n, page in enumerate(reader.pages, 1)]
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(data, "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer", "form"]):
        tag.decompose()
    sections, title, lines = [], "introduction", []
    for tag in (soup.find("main") or soup).find_all(["h1", "h2", "h3", "p", "li"]):
        text = tag.get_text(" ", strip=True)
        if tag.name in ("h1", "h2", "h3"):
            sections.append((f"section « {title} »", "\n".join(lines)))
            title, lines = text, [text]
        elif text:
            lines.append(text)
    sections.append((f"section « {title} »", "\n".join(lines)))
    return sections


def chunk(text, size=700, overlap=150):
    words, chunks, current = text.split(), [], []
    for word in words:
        current.append(word)
        if len(" ".join(current)) >= size:
            chunks.append(" ".join(current))
            kept = []
            while current and len(" ".join([current[-1], *kept])) <= overlap:
                kept.insert(0, current.pop())
            current = kept
    if current:
        chunks.append(" ".join(current))
    return chunks


def build_chunks(inventory, raw_dir, out):
    raw_dir, out = Path(raw_dir), Path(out)
    raw_dir.mkdir(parents=True, exist_ok=True)
    rows, failed = [], []
    for doc in pd.read_csv(inventory, dtype=str).to_dict("records"):
        cache = raw_dir / doc["id"]
        try:
            if not cache.exists():  # un fichier placé à la main est réutilisé
                cache.write_bytes(download(doc["lien"]))
            parts = extract(cache.read_bytes())
        except Exception as error:  # un document en panne ne bloque pas les autres
            failed.append((doc["id"], str(error)[:80]))
            continue
        found = [
            {"doc": doc["id"], "titre": doc["titre"], "organisme": doc["organisme"], "date": doc["date"],
             "lien": doc["lien"], "repere": where, "texte": piece}
            for where, text in parts for piece in chunk(text) if len(piece) > 60
        ]
        if not found:
            failed.append((doc["id"], "aucun texte extrait"))
        rows += found
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    print(f"{len(rows)} passages, {len({r['doc'] for r in rows})} documents lus")
    for doc_id, reason in failed:
        print("échec", doc_id, reason)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--inventory", default="corpus/inventaire.csv")
    p.add_argument("--raw", default="data/corpus")
    p.add_argument("--out", default="data/chunks.jsonl")
    a = p.parse_args()
    build_chunks(a.inventory, a.raw, a.out)
