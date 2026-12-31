"""Grad-CAM : montre les zones de l'image qui ont pesé dans la décision (F3)."""
import argparse

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from PIL import Image

from src.data.split import CLASSES
from src.vision.dataset import build_transform
from src.vision.model import build_model, last_conv_layer
from src.vision.train import settings


def grad_cam(model, layer, x):
    """Retourne la carte (entre 0 et 1) et les probabilités pour une image."""
    saved = {}
    handle = layer.register_forward_hook(lambda m, i, o: saved.update(maps=o))
    model.eval()
    logits = model(x)
    handle.remove()
    # gradient du score de la classe prédite par rapport aux cartes de la couche
    grads = torch.autograd.grad(logits[0, logits[0].argmax()], saved["maps"])[0]
    weights = grads.mean(dim=(2, 3), keepdim=True)  # importance de chaque carte
    cam = F.relu((weights * saved["maps"]).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)[0, 0]
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam.detach(), logits[0].softmax(0).detach()


def explain(image_path, weights_path, name="resnet18", out=None):
    cfg = settings(name)
    model = build_model(name, len(CLASSES), pretrained=False)
    model.load_state_dict(torch.load(weights_path, map_location="cpu"))
    image = Image.open(image_path).convert("RGB")
    x = build_transform(False, cfg["size"], cfg["stats"])(image)[None]
    cam, probs = grad_cam(model, last_conv_layer(model, name), x)
    top = [(CLASSES[i], probs[i].item()) for i in probs.argsort(descending=True)[:3]]  # F2

    plt.figure(figsize=(6, 6))
    plt.imshow(image.resize((cfg["size"], cfg["size"])))
    plt.imshow(cam, cmap="jet", alpha=0.4)
    plt.title("  ".join(f"{c} {p:.0%}" for c, p in top))
    plt.axis("off")
    if out:
        plt.savefig(out, bbox_inches="tight")
    plt.show()
    return top


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("image")
    p.add_argument("weights")
    p.add_argument("--model", default="resnet18")
    p.add_argument("--out", default="gradcam.png")
    a = p.parse_args()
    print(explain(a.image, a.weights, a.model, a.out))
