import pandas as pd
import torch
from PIL import Image

from src.data.split import CLASSES
from src.vision.dataset import WasteDataset
from src.vision.gradcam import grad_cam
from src.vision.model import ScratchCNN, build_model, last_conv_layer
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


def test_resnet_has_six_outputs():
    model = build_model("resnet18", pretrained=False)
    assert model(torch.zeros(1, 3, 224, 224)).shape == (1, 6)


def test_gradcam_map():
    model = build_model("scratch")
    cam, probs = grad_cam(model, last_conv_layer(model, "scratch"), torch.rand(1, 3, 128, 128))
    assert cam.shape == (128, 128) and 0 <= cam.min() and cam.max() <= 1
    assert abs(probs.sum().item() - 1) < 1e-5
