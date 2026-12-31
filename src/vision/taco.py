"""Test externe : recadre des objets TACO et les range dans nos 6 classes."""
import argparse
import io
import json
import random
import urllib.request
from pathlib import Path

import pandas as pd
from PIL import Image, ImageOps

from src.data.split import CLASSES

ANNOTATIONS = "https://raw.githubusercontent.com/pedropro/TACO/master/data/annotations.json"

# Correspondance TACO -> nos classes. Les catégories ambiguës ou composites
# (brique de boisson, "Other plastic", "Unlabeled litter", mouchoirs...) sont écartées.
MAPPING = {
    "cardboard": ["Toilet tube", "Other carton", "Egg carton", "Corrugated carton", "Meal carton", "Pizza box"],
    "glass": ["Glass bottle", "Glass jar", "Glass cup", "Broken glass"],
    "metal": ["Food Can", "Aerosol", "Drink can", "Metal lid", "Metal bottle cap", "Scrap metal", "Aluminium foil"],
    "paper": ["Magazine paper", "Wrapping paper", "Normal paper", "Paper bag"],
    "plastic": ["Clear plastic bottle", "Other plastic bottle", "Plastic bottle cap", "Plastic lid",
                "Disposable plastic cup", "Other plastic cup", "Plastic film", "Other plastic wrapper",
                "Single-use carrier bag", "Disposable food container", "Spread tub", "Tupperware"],
    "trash": ["Cigarette", "Styrofoam piece", "Foam cup", "Foam food container", "Crisp packet",
              "Aluminium blister pack", "Carded blister pack", "Food waste", "Shoe"],
}


def select_objects(coco, per_class=25, min_side=80, seed=42):
    """Choisit des objets assez grands, au plus un par photo."""
    to_label = {name: label for label, names in MAPPING.items() for name in names}
    names = {c["id"]: c["name"] for c in coco["categories"]}
    images = {i["id"]: i for i in coco["images"]}
    anns = [a for a in coco["annotations"]
            if names[a["category_id"]] in to_label and min(a["bbox"][2:]) >= min_side]
    random.Random(seed).shuffle(anns)
    used, counts, rows = set(), {c: 0 for c in CLASSES}, []
    # les classes rares choisissent leurs photos en premier
    available = {c: sum(to_label[names[a["category_id"]]] == c for a in anns) for c in CLASSES}
    for label in sorted(CLASSES, key=available.get):
        for a in anns:
            category = names[a["category_id"]]
            if to_label[category] != label or a["image_id"] in used or counts[label] >= per_class:
                continue
            img = images[a["image_id"]]
            used.add(a["image_id"])
            counts[label] += 1
            rows.append({"path": f"{label}/{a['id']}.jpg", "label": label, "category": category,
                         "url": img["flickr_url"], "license": img.get("license") or "non précisée",
                         "width": img["width"], "height": img["height"], "bbox": a["bbox"]})
    return rows


def crop(image, bbox, size, margin=0.1):
    """Recadre avec une marge ; corrige l'échelle si l'image a été redimensionnée."""
    sx, sy = image.width / size[0], image.height / size[1]
    x, y, w, h = bbox
    mx, my = w * margin, h * margin
    return image.crop((
        max(0, int((x - mx) * sx)), max(0, int((y - my) * sy)),
        min(image.width, int((x + w + mx) * sx)), min(image.height, int((y + h + my) * sy)),
    ))


def fetch(url):
    request = urllib.request.Request(url, headers={"User-Agent": "TriMalin (projet étudiant)"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def build(out, per_class=25, annotations=ANNOTATIONS):
    out = Path(out)
    rows = select_objects(json.loads(fetch(annotations)), per_class)
    done = []
    for i, row in enumerate(rows, 1):
        try:
            photo = Image.open(io.BytesIO(fetch(row["url"])))
            photo = ImageOps.exif_transpose(photo).convert("RGB")  # orientation du téléphone
            target = out / row["path"]
            target.parent.mkdir(parents=True, exist_ok=True)
            crop(photo, row["bbox"], (row["width"], row["height"])).save(target, quality=95)
        except OSError as error:
            print("ignorée :", row["url"], error)
            continue
        done.append(row)
        if i % 25 == 0:
            print(f"{i}/{len(rows)}")
    df = pd.DataFrame(done)
    df.to_csv(out / "taco_crops.csv", index=False)
    print(df["label"].value_counts())
    print(f"Total : {len(df)} objets")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--per-class", type=int, default=25)
    a = p.parse_args()
    build(a.out, a.per_class)
