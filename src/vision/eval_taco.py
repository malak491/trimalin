"""Mesure un modèle entraîné sur les objets TACO recadrés (aucun réglage dessus)."""
import argparse
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix

from src.data.split import CLASSES
from src.vision.dataset import build_transform
from src.vision.model import build_model
from src.vision.train import macro_f1, settings


@torch.no_grad()
def evaluate(crops_dir, weights, name="resnet18", out="outputs"):
    crops_dir, out = Path(crops_dir), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = settings(name)
    model = build_model(name, len(CLASSES), pretrained=False)
    model.load_state_dict(torch.load(weights, map_location="cpu"))
    model.eval()
    transform = build_transform(False, cfg["size"], cfg["stats"])
    df = pd.read_csv(crops_dir / "taco_crops.csv")
    preds, scores = [], []
    for path in df["path"]:
        x = transform(Image.open(crops_dir / path).convert("RGB"))[None]
        probs = model(x).softmax(1)[0]
        preds.append(CLASSES[int(probs.argmax())])
        scores.append(float(probs.max()))
    df["pred"], df["score"] = preds, scores
    df[["path", "category", "label", "pred", "score"]].to_csv(out / f"taco_predictions_{name}.csv", index=False)
    print(classification_report(df.label, df.pred, labels=CLASSES, zero_division=0))
    score = macro_f1([CLASSES.index(c) for c in df.label], [CLASSES.index(c) for c in df.pred])
    print(f"F1 macro TACO : {score:.3f} sur {len(df)} objets")
    table = pd.DataFrame(confusion_matrix(df.label, df.pred, labels=CLASSES), index=CLASSES, columns=CLASSES)
    table.to_csv(out / f"confusion_taco_{name}.csv")
    print(table)
    return score


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("crops_dir")
    p.add_argument("weights")
    p.add_argument("--model", default="resnet18")
    p.add_argument("--out", default="outputs")
    a = p.parse_args()
    evaluate(a.crops_dir, a.weights, a.model, a.out)
