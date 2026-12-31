"""CNN construit de zéro : 4 blocs convolutifs puis un classifieur."""
from torch import nn
from torchvision import models


def block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


class ScratchCNN(nn.Module):
    def __init__(self, n_classes=6):
        super().__init__()
        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 256))
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(256, n_classes)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def build_model(name, n_classes=6, pretrained=True):
    """'scratch' : notre CNN ; 'resnet18' : réseau pré-entraîné sur ImageNet."""
    if name == "scratch":
        return ScratchCNN(n_classes)
    if name == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, n_classes)  # nouvelle tête
        return model
    raise ValueError(f"Modèle inconnu : {name}")


def last_conv_layer(model, name):
    """Couche observée par Grad-CAM."""
    return model.features[-1] if name == "scratch" else model.layer4
