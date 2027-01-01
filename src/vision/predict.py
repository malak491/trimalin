"""Prédiction d'une photo (F1, F2) et seuil de doute (F4).

Le seuil est fixé sur la validation, jamais sur le test ni sur les photos de contrôle.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps

from src.data.split import CLASSES, find_root
from src.vision.dataset import build_transform
from src.vision.model import build_model
from src.vision.train import settings

FORMATS = {".jpg", ".jpeg", ".png"}
MAX_BYTES = 10 * 1024 * 1024
QUESTION = "Je ne suis pas sûr. Pouvez-vous photographier le logo de tri ou la matière de plus près ?"


def load_image(path):
    """F1 : JPG ou PNG, 10 Mo au plus, avec un message d'erreur clair."""
    path = Path(path)
    if path.suffix.lower() not in FORMATS:
        raise ValueError(f"Format refusé ({path.suffix or 'sans extension'}) : envoyez une image JPG ou PNG.")
    if path.stat().st_size > MAX_BYTES:
        raise ValueError("Image trop lourde : 10 Mo au maximum.")
    try:
        with Image.open(path) as image:
            if image.format not in {"JPEG", "PNG", "MPO"}:  # MPO : JPEG de certains téléphones
                raise ValueError("Le contenu du fichier n'est ni JPG ni PNG.")
            return ImageOps.exif_transpose(image).convert("RGB")  # photo remise à l'endroit
    except OSError as error:
        raise ValueError("Image illisible ou abîmée.") from error


def load_model(weights, name="resnet18"):
    model = build_model(name, len(CLASSES), pretrained=False)
    model.load_state_dict(torch.load(weights, map_location="cpu"))
    return model.eval()


@torch.no_grad()
def top3(model, image, name="resnet18"):
    """F2 : les trois classes les plus probables avec leur score."""
    cfg = settings(name)
    x = build_transform(False, cfg["size"], cfg["stats"])(image)[None]
    probs = model(x).softmax(1)[0]
    return [(CLASSES[int(i)], float(probs[i])) for i in probs.argsort(descending=True)[:3]]


def choose_threshold(confidences, correct, keep=0.95):
    """Seuil qui laisse passer `keep` des bonnes réponses de la validation."""
    good = np.asarray(confidences)[np.asarray(correct, dtype=bool)]
    return float(np.quantile(good, 1 - keep))


def calibrate(data_dir, weights, csv, out, name="resnet18"):
    model, root = load_model(weights, name), find_root(data_dir)
    val = pd.read_csv(csv).query("split == 'val'")
    confidences, correct = [], []
    for row in val.itertuples():
        label, score = top3(model, load_image(root / row.path), name)[0]
        confidences.append(score)
        correct.append(label == row.label)
    threshold = choose_threshold(confidences, correct)
    confidences, correct = np.array(confidences), np.array(correct)
    flagged = confidences < threshold
    result = {
        "seuil": round(threshold, 4),
        "regle": "95 % des bonnes réponses de validation passent",
        "images_validation": len(val),
        "signalees_parmi_bonnes": round(float(flagged[correct].mean()), 3),
        "signalees_parmi_erreurs": round(float(flagged[~correct].mean()), 3) if (~correct).any() else None,
    }
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / "seuil.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def check_folder(folder, weights, threshold, name="resnet18"):
    """Passe toutes les photos d'un dossier et signale les cas douteux."""
    model = load_model(weights, name)
    rows = []
    for path in sorted(p for p in Path(folder).rglob("*") if p.is_file()):
        try:
            (label, score), *others = top3(model, load_image(path), name)
        except ValueError as error:
            print(f"{path.name} : {error}")
            continue
        rows.append({
            "photo": path.name, "classe": label, "score": round(score, 4),
            "suivantes": " ".join(f"{c}:{s:.2f}" for c, s in others),
            "signalee": score < threshold,
        })
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["calibrate", "check"])
    p.add_argument("folder", help="calibrate : données TrashNet ; check : dossier de photos")
    p.add_argument("weights")
    p.add_argument("--csv", default="splits.csv")
    p.add_argument("--out", default="results")
    a = p.parse_args()
    if a.command == "calibrate":
        print(json.dumps(calibrate(a.folder, a.weights, a.csv, a.out), ensure_ascii=False, indent=2))
        return
    threshold = json.loads((Path(a.out) / "seuil.json").read_text(encoding="utf-8"))["seuil"]
    table = check_folder(a.folder, a.weights, threshold)
    table.to_csv(Path(a.out) / "seuil_photos.csv", index=False)
    print(table.to_string(index=False))
    print(f"\nSeuil {threshold} : {int(table.signalee.sum())} photos signalées sur {len(table)}")
    print("Message à l'utilisateur :", QUESTION)


if __name__ == "__main__":
    main()
