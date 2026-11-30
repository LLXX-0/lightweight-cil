"""Small backbones used in the experiments."""
from __future__ import annotations

import torch.nn as nn
from torchvision.models import resnet18


class SmallCNN(nn.Module):
    """A compact CNN for 28x28 grayscale inputs."""

    def __init__(self, num_classes: int = 10, in_channels: int = 1) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def resnet18_cifar(num_classes: int = 10) -> nn.Module:
    """ResNet-18 adapted to 32x32 CIFAR inputs, trained from scratch."""
    model = resnet18(weights=None, num_classes=num_classes)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model


def build_model(name: str, num_classes: int = 10, in_channels: int = 1) -> nn.Module:
    name = name.lower()
    if name == "smallcnn":
        return SmallCNN(num_classes=num_classes, in_channels=in_channels)
    if name == "resnet18":
        if in_channels != 3:
            raise ValueError("ResNet-18 expects 3-channel inputs")
        return resnet18_cifar(num_classes=num_classes)
    raise ValueError(f"Unknown model: {name}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
