import copy
import torch
import torch.nn as nn

def clone_model(model: nn.Module) -> nn.Module:
    """Deep copy model with same device/dtype."""
    new_m = copy.deepcopy(model)
    return new_m

@torch.no_grad()
def sgd_update(model: nn.Module, grads, lr: float):
    """In-place SGD update: p <- p - lr * g."""
    i = 0
    for p in model.parameters():
        if p.requires_grad:
            p.data.add_(grads[i], alpha=-lr)
            i += 1

def loss_and_grads(model: nn.Module, x, y, criterion, create_graph: bool = False):
    """Forward, compute loss, and grads wrt params (list of tensors)."""
    model.zero_grad(set_to_none=True)
    out = model(x)
    loss = criterion(out, y)
    params = [p for p in model.parameters() if p.requires_grad]
    grads = torch.autograd.grad(loss, params, create_graph=create_graph, retain_graph=False)
    return loss, grads

def flat_norm2(tensors) -> torch.Tensor:
    """L2 norm of concatenated tensors."""
    return torch.sqrt(sum([t.pow(2).sum() for t in tensors]) + 1e-12)

@torch.no_grad()
def param_distance(m1: nn.Module, m2: nn.Module) -> torch.Tensor:
    """L2 distance between two models' parameters."""
    s = 0.0
    for p1, p2 in zip(m1.parameters(), m2.parameters()):
        if p1.requires_grad and p2.requires_grad:
            s += torch.sum((p1.detach() - p2.detach()) ** 2).item()
    return torch.tensor(s).sqrt()

def to_device_batch(x, y, device):
    """Move batch to device."""
    return x.to(device, non_blocking=True), torch.as_tensor(y, device=device)
