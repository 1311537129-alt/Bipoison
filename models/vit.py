# models/vit.py
import torch.nn as nn

def make_vit_base_patch16_224(num_classes: int = 10, pretrained: bool = True) -> nn.Module:
    """ViT-B/16 224. Prefer timm; fallback to torchvision if available."""
    # Try timm first (recommended)
    try:
        import timm
        m = timm.create_model(
            "vit_base_patch16_224",
            pretrained=pretrained,
            num_classes=num_classes
        )
        return m
    except Exception:
        pass

    # Fallback to torchvision vit_b_16 (needs newer torchvision)
    try:
        from torchvision.models import vit_b_16, ViT_B_16_Weights
        weights = ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None
        m = vit_b_16(weights=weights)
        m.heads.head = nn.Linear(m.heads.head.in_features, num_classes)
        return m
    except Exception as e:
        raise RuntimeError(
        ) from e
