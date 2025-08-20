import torch
import torch.nn as nn
from torchvision import datasets, transforms, models


def get_grad_norm(model: nn.Module) -> float:
    """L2 norm of all parameter gradients."""
    total = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total += p.grad.detach().pow(2).sum().item()
    return total ** 0.5

def make_resnet18(num_classes=10, pretrained=False):
    """ResNet-18 with CIFAR-10 head."""
    m = models.resnet18(weights=None if not pretrained else models.ResNet18_Weights.DEFAULT)
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m

def make_mobilenet_v3_small(num_classes=10, pretrained=False):
    """MobileNetV3-Small with CIFAR-10 head."""
    m = models.mobilenet_v3_small(weights=None if not pretrained else models.MobileNet_V3_Small_Weights.DEFAULT)
    in_f = m.classifier[-1].in_features
    m.classifier[-1] = nn.Linear(in_f, num_classes)
    return m


def psm_select_subpopulation(
    dataset,                   # torch Dataset returning (image, label)
    proxy_models,              # list[nn.Module]
    K=500,                     # top-K sensitive samples
    sample_limit=None,         # limit number of samples for speed (None=all)
    device=None,               # "cuda" or "cpu"
):
    """
    Implement PSM: compute sensitivity score per sample using multiple proxies.
    Score = mean over proxies of (||grad||_2 / mean_grad_norm_of_that_proxy).
    Return: indices of top-K samples and their scores.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    criterion = nn.CrossEntropyLoss()

    # Put proxies to device and set eval() to avoid BN batch-size=1 error.  <-- FIX
    for m in proxy_models:
        m.to(device)
        m.eval()  # BN/Dropout in eval; grads still flow.
        for p in m.parameters():
            p.requires_grad_(True)  # ensure grads are enabled

    # Choose which sample indices to process
    N = len(dataset)
    idxs = list(range(N if sample_limit is None else min(sample_limit, N)))

    # Precompute mean grad norm for each proxy
    grad_norm_means = {}
    for m in proxy_models:
        total = 0.0
        for i in idxs:
            x_i, y_i = dataset[i]
            x_i = x_i.unsqueeze(0).to(device)     # [1,C,H,W]
            y_i = torch.tensor([y_i], device=device)
            m.zero_grad(set_to_none=True)
            out = m(x_i)
            loss = criterion(out, y_i)
            loss.backward()
            gn = get_grad_norm(m)
            total += gn
        grad_norm_means[m] = total / len(idxs)

    # Compute sensitivity score for each sample
    sensitivity_scores = []  # list of (score, index)
    for i in idxs:
        score = 0.0
        for m in proxy_models:
            x_i, y_i = dataset[i]
            x_i = x_i.unsqueeze(0).to(device)
            y_i = torch.tensor([y_i], device=device)
            m.zero_grad(set_to_none=True)
            out = m(x_i)
            loss = criterion(out, y_i)
            loss.backward()
            gn = get_grad_norm(m)
            denom = grad_norm_means[m] + 1e-12   # avoid div-by-zero
            score += (gn / denom)
        score /= len(proxy_models)
        sensitivity_scores.append((score, i))

    # Sort by score desc and take top-K
    sensitivity_scores.sort(key=lambda x: x[0], reverse=True)
    topK = sensitivity_scores[:K]
    S_target_indices = [idx for _, idx in topK]
    return S_target_indices, topK

if __name__ == "__main__":
    # Basic transform; keep simple
    transform = transforms.Compose([
        transforms.ToTensor(),  # [0,1]
    ])

    # CIFAR-10 train split
    train_set = datasets.CIFAR10(root="./data", train=True, download=True, transform=transform)

    # Build proxy models (no pretrained to avoid internet)
    proxy_models = [
        make_resnet18(num_classes=10, pretrained=False),
        make_mobilenet_v3_small(num_classes=10, pretrained=False),
    ]

    # Hyperparams
    K = 500                 # top-K
    sample_limit = 2000     # speed; set None for all
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Run PSM
    S_target_indices, scored = psm_select_subpopulation(
        dataset=train_set,
        proxy_models=proxy_models,
        K=K,
        sample_limit=sample_limit,
        device=device,
    )

    # Report
    print(f"Processed samples: {min(sample_limit or len(train_set), len(train_set))}")
    print(f"Top-K indices (first 10): {S_target_indices[:10]}")
    print(f"Top-1 (score, idx): {scored[0] if len(scored)>0 else None}")
