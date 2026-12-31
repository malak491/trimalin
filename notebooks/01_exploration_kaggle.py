# Kaggle : un bloc "# %%" = une cellule. Réglages : Internet ON, accélérateur None.

# %% 1. Récupérer le code et les données
!git clone https://github.com/VOTRE_COMPTE/trimalin.git
%cd trimalin
!wget -q https://huggingface.co/datasets/garythung/trashnet/resolve/main/dataset-resized.zip -O /tmp/trashnet.zip
!unzip -q -o /tmp/trashnet.zip -d /tmp/trashnet

# %% 2. Découpage
!python -m src.data.split /tmp/trashnet --out /kaggle/working/splits.csv

# %% 3. Répartition des classes
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image
from src.data.split import find_root

df = pd.read_csv("/kaggle/working/splits.csv")
root = find_root("/tmp/trashnet")
df["label"].value_counts().plot.bar(title="Images par classe")
plt.show()

# %% 4. Exemples par classe
fig, axes = plt.subplots(6, 5, figsize=(12, 13))
for row, (label, sub) in zip(axes, df.groupby("label")):
    for ax, path in zip(row, sub["path"].sample(5, random_state=42)):
        ax.imshow(Image.open(root / path))
        ax.set_title(label)
        ax.axis("off")
plt.show()

# %% 5. Contrôle visuel des groupes de doublons
big = df["group"].value_counts()
for group in big[big > 1].head(5).index:
    paths = df[df.group == group]["path"].head(6)
    fig, axes = plt.subplots(1, len(paths), figsize=(3 * len(paths), 3))
    for ax, path in zip(axes, paths):
        ax.imshow(Image.open(root / path))
        ax.set_title(path, fontsize=8)
        ax.axis("off")
    plt.show()
