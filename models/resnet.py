# models/resnet.py
import torch.nn as nn
from torchvision import models

def make_resnet18(num_classes: int = 10, pretrained: bool = False) -> nn.Module:
    """ResNet-18 for CIFAR-10."""
    # Handle weights API changes across torchvision versions
    weights = None
    if pretrained:
        try:
            weights = models.ResNet18_Weights.DEFAULT
        except Exception:
            weights = "IMAGENET1K_V1"  # legacy

    m = models.resnet18(weights=weights if pretrained else None)
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m
