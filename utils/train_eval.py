import torch
import torch.nn as nn
from typing import Iterable

@torch.no_grad()
def evaluate_accuracy(model, loader, device) -> float:
    """Top-1 accuracy on a clean loader."""
    model.eval()
    correct, total = 0, 0
    for x, y, *rest in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += y.numel()
    return correct / max(1, total)

@torch.no_grad()
def evaluate_asr_target(model, loader_target, y_target: int, device) -> float:
    """ASR on target subset: fraction predicted as y_target."""
    model.eval()
    hit, total = 0, 0
    for x, _, *rest in loader_target:
        x = x.to(device, non_blocking=True)
        logits = model(x)
        pred = logits.argmax(dim=1)
        hit += (pred == y_target).sum().item()
        total += pred.numel()
    return hit / max(1, total)
