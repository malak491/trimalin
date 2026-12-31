"""Chargement des images selon splits.csv, avec augmentation pour l'entraînement."""
from pathlib import Path

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

from src.data.split import CLASSES


IMAGENET = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
SIMPLE = ([0.5] * 3, [0.5] * 3)


def build_transform(train, size=128, stats=SIMPLE):
    steps = [T.Resize((size, size))]
    if train:  # augmentation : seulement sur l'entraînement
        steps = [
            T.RandomResizedCrop(size, scale=(0.6, 1.0)),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.RandomRotation(20, fill=255),
            T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
        ]
    steps += [T.ToTensor(), T.Normalize(*stats)]
    return T.Compose(steps)


class WasteDataset(Dataset):
    def __init__(self, csv_path, root, split, size=128, stats=SIMPLE):
        df = pd.read_csv(csv_path)
        self.df = df[df["split"] == split].reset_index(drop=True)
        self.root = Path(root)
        self.transform = build_transform(split == "train", size, stats)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        image = Image.open(self.root / row["path"]).convert("RGB")
        return self.transform(image), CLASSES.index(row["label"])
