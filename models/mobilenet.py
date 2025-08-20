# models/mobilenet.py
import torch.nn as nn
from torchvision import models

def make_mobilenet_v3_small(num_classes: int = 10, pretrained: bool = False) -> nn.Module:
    """MobileNetV3-Small for CIFAR-10."""
    weights = None
    if pretrained:
        try:
            weights = models.MobileNet_V3_Small_Weights.DEFAULT
        except Exception:
            weights = "IMAGENET1K_V1"

    m = models.mobilenet_v3_small(weights=weights if pretrained else None)
    in_f = m.classifier[-1].in_features
    m.classifier[-1] = nn.Linear(in_f, num_classes)
    return m
