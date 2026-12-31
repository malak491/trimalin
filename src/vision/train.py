"""Entraînement des modèles de vision. Le meilleur modèle est choisi sur la validation."""
import argparse
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader

from src.data.split import CLASSES, find_root
from src.vision.dataset import IMAGENET, SIMPLE, WasteDataset
from src.vision.model import build_model


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def class_weights(labels):
    """Poids plus forts pour les classes rares (trash)."""
    counts = np.array([max((labels == c).sum(), 1) for c in CLASSES])
    return torch.tensor(counts.sum() / (len(CLASSES) * counts), dtype=torch.float32)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    y_true, y_pred = [], []
    for x, y in loader:
        y_pred += model(x.to(device)).argmax(1).cpu().tolist()
        y_true += y.tolist()
    return y_true, y_pred


def macro_f1(y_true, y_pred):
    return f1_score(y_true, y_pred, labels=range(len(CLASSES)), average="macro", zero_division=0)


def settings(name):
    """Réglages propres à chaque modèle."""
    if name == "scratch":
        return {"size": 128, "stats": SIMPLE, "epochs": 40, "file": "scratch_cnn"}
    return {"size": 224, "stats": IMAGENET, "epochs": 15, "file": name}


def param_groups(model, name, lr):
    """Pré-entraîné : petit pas pour le corps, pas 10 fois plus grand pour la tête."""
    if name == "scratch":
        return [{"params": model.parameters(), "lr": 3e-3}]
    head = list(model.fc.parameters())
    body = [p for n, p in model.named_parameters() if not n.startswith("fc.")]
    return [{"params": body, "lr": lr}, {"params": head, "lr": lr * 10}]


def train(args):
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Appareil :", device)
    root = find_root(args.data_dir)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cfg = settings(args.model)
    epochs = args.epochs or cfg["epochs"]
    loaders = {}
    for split in ["train", "val"]:
        data = WasteDataset(args.csv, root, split, cfg["size"], cfg["stats"])
        loaders[split] = DataLoader(data, args.batch, shuffle=split == "train", num_workers=args.workers)

    model = build_model(args.model, len(CLASSES), not args.no_pretrained).to(device)
    weights = class_weights(loaders["train"].dataset.df["label"]).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    groups = param_groups(model, args.model, args.lr)
    optimizer = torch.optim.AdamW(groups, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, [g["lr"] for g in groups], epochs=epochs, steps_per_epoch=len(loaders["train"])
    )

    best, history, start = -1.0, [], time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for x, y in loaders["train"]:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
            scheduler.step()
            total += loss.item() * len(y)
        score = macro_f1(*predict(model, loaders["val"], device))
        train_loss = total / len(loaders["train"].dataset)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_f1": score})
        print(f"époque {epoch:02d}  perte {train_loss:.3f}  F1 val {score:.3f}")
        if score > best:
            best = score
            torch.save(model.state_dict(), out / f"{cfg['file']}.pt")
    pd.DataFrame(history).to_csv(out / f"history_{args.model}.csv", index=False)
    print(f"Meilleur F1 val : {best:.3f}  Durée : {(time.time() - start) / 60:.1f} min")


def evaluate(args):
    """À lancer une seule fois, quand les réglages sont terminés."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = settings(args.model)
    model = build_model(args.model, len(CLASSES), pretrained=False).to(device)
    model.load_state_dict(torch.load(Path(args.out) / f"{cfg['file']}.pt", map_location=device))
    data = WasteDataset(args.csv, find_root(args.data_dir), "test", cfg["size"], cfg["stats"])
    y_true, y_pred = predict(model, DataLoader(data, args.batch, num_workers=args.workers), device)
    print(classification_report(y_true, y_pred, labels=range(len(CLASSES)), target_names=CLASSES, zero_division=0))
    print(f"F1 macro test : {macro_f1(y_true, y_pred):.3f}")
    matrix = confusion_matrix(y_true, y_pred, labels=range(len(CLASSES)))
    table = pd.DataFrame(matrix, index=CLASSES, columns=CLASSES)
    table.to_csv(Path(args.out) / f"confusion_test_{args.model}.csv")
    print(table)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data_dir")
    p.add_argument("--csv", default="splits.csv")
    p.add_argument("--out", default="outputs")
    p.add_argument("--model", choices=["scratch", "resnet18"], default="scratch")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4, help="pas du modèle pré-entraîné")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--test", action="store_true", help="évaluer sur le test")
    args = p.parse_args()
    evaluate(args) if args.test else train(args)


if __name__ == "__main__":
    main()
