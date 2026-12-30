"""Preprocessing and model shared by training and the demo."""
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

CLASSES = ["Real", "Obliteration", "Central rotation", "Z-cut"]
BORDER = 4  # pixels trimmed from every side so frame artefacts are not a clue

_tensor = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def preprocess(img: Image.Image):
    img = img.convert("L")
    img = img.crop((BORDER, BORDER, img.width - BORDER, img.height - BORDER))
    return _tensor(img.convert("RGB"))


def build_model(pretrained: bool = False):
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    return model
