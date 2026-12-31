import pandas as pd
import torch
from PIL import Image

from src.data.split import CLASSES
from src.vision.dataset import WasteDataset
from src.vision.model import ScratchCNN
from src.vision.train import class_weights


def test_model_output_shape():
    assert ScratchCNN(6)(torch.zeros(2, 3, 128, 128)).shape == (2, 6)


def test_dataset(tmp_path):
    Image.new("RGB", (512, 384)).save(tmp_path / "a.jpg")
    pd.DataFrame([{"path": "a.jpg", "label": "glass", "split": "train"}]).to_csv(tmp_path / "s.csv")
    x, y = WasteDataset(tmp_path / "s.csv", tmp_path, "train")[0]
    assert x.shape == (3, 128, 128) and y == CLASSES.index("glass")


def test_rare_class_has_bigger_weight():
    labels = pd.Series(["paper"] * 10 + ["trash"])
    w = class_weights(labels)
    assert w[CLASSES.index("trash")] > w[CLASSES.index("paper")]
