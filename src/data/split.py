"""Découpage train/val/test stratifié, sans séparer les images quasi identiques (C4)."""
import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}


def dhash(path, size=16):
    """Empreinte visuelle : compare chaque pixel à son voisin (image réduite en gris)."""
    img = Image.open(path).convert("L").resize((size + 1, size), Image.LANCZOS)
    px = np.asarray(img, dtype=np.int16)
    return (px[:, 1:] > px[:, :-1]).flatten()


def group_duplicates(hashes, threshold):
    """Numéro de groupe par image ; deux empreintes proches vont dans le même groupe."""
    parent = list(range(len(hashes)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    matrix = np.array(hashes)
    for i in range(len(matrix) - 1):
        distances = (matrix[i + 1:] != matrix[i]).sum(axis=1)
        for j in np.nonzero(distances <= threshold)[0]:
            parent[find(i + 1 + int(j))] = find(i)
    return [find(i) for i in range(len(hashes))]


def assign_splits(df, seed=42):
    """Répartit les groupes entiers, classe par classe, selon RATIOS."""
    df = df.copy()
    df["split"] = ""
    rng = random.Random(seed)
    for label in sorted(df["label"].unique()):
        sub = df[df["label"] == label]
        groups = [list(idx) for idx in sub.groupby("group").groups.values()]
        rng.shuffle(groups)
        groups.sort(key=len, reverse=True)  # les gros groupes d'abord
        counts = {name: 0 for name in RATIOS}
        for members in groups:
            # le split le plus en retard sur sa cible reçoit le groupe
            name = max(RATIOS, key=lambda s: RATIOS[s] * len(sub) - counts[s])
            df.loc[members, "split"] = name
            counts[name] += len(members)
    return df


def find_root(data_dir):
    """Trouve le dossier qui contient les 6 dossiers de classes."""
    data_dir = Path(data_dir)
    for folder in [data_dir, *sorted(p for p in data_dir.rglob("*") if p.is_dir())]:
        if "__MACOSX" not in folder.parts and all((folder / c).is_dir() for c in CLASSES):
            return folder
    raise FileNotFoundError(f"Les dossiers {CLASSES} sont introuvables dans {data_dir}")


def build_split(data_dir, threshold=10, seed=42):
    root = find_root(data_dir)
    rows = []
    for label in CLASSES:
        for path in sorted((root / label).iterdir()):
            if path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                rows.append({"path": path.relative_to(root).as_posix(), "label": label})
    df = pd.DataFrame(rows)
    # doublons cherchés à l'intérieur d'une même classe
    df["group"] = ""
    for label, sub in df.groupby("label"):
        ids = group_duplicates([dhash(root / p) for p in sub["path"]], threshold)
        df.loc[sub.index, "group"] = [f"{label}_{i}" for i in ids]
    return assign_splits(df, seed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data_dir")
    parser.add_argument("--out", default="splits.csv")
    parser.add_argument("--threshold", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = build_split(args.data_dir, args.threshold, args.seed)
    df.to_csv(args.out, index=False)
    print(pd.crosstab(df["label"], df["split"], margins=True))
    sizes = df["group"].value_counts()
    print(f"\nGroupes de doublons (2 images ou plus) : {(sizes > 1).sum()}")
    print(f"Taille du plus grand groupe : {sizes.max()}")


if __name__ == "__main__":
    main()
