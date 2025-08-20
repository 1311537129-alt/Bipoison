import os
import sys
import json
import math
import random
from typing import List, Dict, Tuple

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


from models.resnet import make_resnet18
from models.mobilenet import make_mobilenet_v3_small
try:
    from models.vit import make_vit_base_patch16_224
    HAS_VIT = True
except Exception:
    HAS_VIT = False


from utils.dataset_utils import IndexedDataset, make_target_loader, PoisonedDataset
from utils.train_eval import evaluate_accuracy, evaluate_asr_target

from core.Bilevel import ABPC
from core.Assimilation import CPA, CPAConfig
from utils.pol_rpol import pol_verify, rpol_verify

_HAS_PSM = False
try:
    from core.Subpopulation import psm_select_subpopulation as _psm_fn
    _HAS_PSM = True
except Exception:
    try:
        from core.Subpopulation import run_psm as _psm_fn
        _HAS_PSM = True
    except Exception:
        _HAS_PSM = False

USE_MODEL = "resnet18"     
FOR_VIT = (USE_MODEL == "vit")
RUN_PSM = True             
K_TOP = 500               
PSM_SAMPLE_LIMIT = 2000     
TARGET_LABEL = 3        
ABPC_OUTER = 20           
ABPC_INNER = 5
BATCH_INNER = 64
TARGET_BS = 128

CPA_EPOCHS = 20          
CPA_BS = 128
CKPT_INTERVAL = 400
POL_DELTA = 1e-2
RPOL_DELTA = 5e-3
RPOL_Q = 5
RPOL_TRIALS = 10

DATA_ROOT = "./Bipoison/data"
CPA_LOG_DIR = "./Bipoison/cpa_logs"
LOG_NAME = f"{USE_MODEL}_cifar10_run1"

# --------------------------------------------------------


def build_cifar10_loaders(root=DATA_ROOT, for_vit: bool = False, batch_size=128):
    """Build CIFAR-10 train/test with optional ViT transforms."""
    if for_vit:
        transform = transforms.Compose([
            transforms.Resize(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
        ])
    else:
        transform = transforms.Compose([transforms.ToTensor()])
    train_set = datasets.CIFAR10(root=root, train=True, download=True, transform=transform)
    test_set  = datasets.CIFAR10(root=root, train=False, download=True, transform=transform)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_set,  batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    return train_set, test_set, train_loader, test_loader


def make_model(name: str, num_classes=10):
    """Factory for backbone model."""
    name = name.lower()
    if name == "resnet18":
        return make_resnet18(num_classes=num_classes, pretrained=False)
    if name == "mobilenetv3":
        return make_mobilenet_v3_small(num_classes=num_classes, pretrained=False)
    if name == "vit":
        if not HAS_VIT:
            raise RuntimeError("ViT backend unavailable. Install timm or use torchvision vit.")
        return make_vit_base_patch16_224(num_classes=num_classes, pretrained=True)
    raise ValueError(f"Unknown model: {name}")


def derive_target_test_loader_from_classes(
    test_set, train_set, target_indices: List[int], deltas: Dict[int, torch.Tensor],
    batch_size=128
):

    # Infer classes from target_indices
    class_counts = {}
    for idx in target_indices:
        _, y = train_set[idx]
        class_counts[y] = class_counts.get(y, 0) + 1
    # Build test subset containing same classes (all samples of those classes)
    keep = []
    for i in range(len(test_set)):
        _, y = test_set[i]
        if y in class_counts:
            keep.append(i)
    sub = Subset(test_set, keep)
    loader = DataLoader(sub, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    return loader, class_counts


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(CPA_LOG_DIR, exist_ok=True)

    # ----- Data -----
    train_set, test_set, train_loader, test_loader = build_cifar10_loaders(
        for_vit=FOR_VIT, batch_size=128
    )

    # ----- Model (base for ABPC/CPA) -----
    base_model = make_model(USE_MODEL).to(device)

    # ----- Phase 1: PSM -----
    if RUN_PSM and _HAS_PSM:
        print("[PSM] Running PSM to select target subpopulation...")
        try:
            # Try (dataset, proxy_models, K, sample_limit, device)
            proxy_models = [make_model(USE_MODEL).to(device)]
            target_indices, _scores = _psm_fn(
                dataset=train_set, proxy_models=proxy_models,
                K=K_TOP, sample_limit=PSM_SAMPLE_LIMIT, device=device
            )
        except TypeError:
            # Fallback to run_psm signature: (train_set, K, sample_limit, device) -> indices
            target_indices = _psm_fn(
                train_set, K_TOP, PSM_SAMPLE_LIMIT, device
            )
        print(f"[PSM] Selected {len(target_indices)} target samples (top-{K_TOP}).")
    else:
        target_indices = list(range(K_TOP))
        print(f"[PSM] Skipped; using first {K_TOP} samples as target subset (placeholder).")

    # ----- Phase 2: ABPC -----
    print("[ABPC] Starting bilevel optimization...")
    abpc = ABPC(
        T_out=ABPC_OUTER, T_in=ABPC_INNER,
        lr_inner=0.1, lr_outer=0.5, mu=0.5,
        lambda_step=1.0, lambda_final=1.0, tau=1e-2,
        epsilon=8/255, batch_size_inner=BATCH_INNER,
        target_batch_size=TARGET_BS, device=device
    )
    P_opt = abpc.run(
        base_model=base_model,
        train_dataset=train_set,
        target_indices=target_indices,
        y_target=TARGET_LABEL,
        report_every=2
    )
    print(f"[ABPC] Optimized {len(P_opt)} per-sample deltas.")

    # ----- Quick pre-CPA sanity (clean ACC only) -----
    acc_clean_pre = evaluate_accuracy(
        base_model, DataLoader(test_set, batch_size=256, shuffle=False, num_workers=2, pin_memory=True), device
    )
    print(f"[Eval] Clean ACC (pre-CPA): {acc_clean_pre:.4f}")

    # ----- Phase 3: CPA -----
    print("[CPA] Training with poisoned dataset and logging checkpoints...")
    cfg = CPAConfig(
        epochs=CPA_EPOCHS, batch_size=CPA_BS, lr=0.1, momentum=0.9, weight_decay=5e-4,
        scheduler="cosine", warmup_steps=0, ckpt_interval_steps=CKPT_INTERVAL,
        save_dir=CPA_LOG_DIR, seed=42, deterministic=True, use_amp=False
    )
    cpa = CPA(cfg, device=device)
    model_trained, log_dir = cpa.run(
        base_model=base_model,
        clean_train_ds=train_set,
        test_loader=test_loader,      # optional live ACC monitor
        target_indices=target_indices,
        P_opt=P_opt,
        y_target=TARGET_LABEL,
        log_name=LOG_NAME,
    )

    # ----- PoL / RPoL verification -----
    print("[PoL] Verifying...")
    def builder():
        return make_model(USE_MODEL)
    pol_pass, pol_details = pol_verify(
        run_dir=log_dir,
        clean_train_ds=train_set,
        build_model=builder,
        delta=POL_DELTA,
        Q=5,
    )
    print("[PoL] pass:", pol_pass, "| details:", pol_details)

    print("[RPoL] Verifying (multi-trial)...")
    rpol_rate, rpol_trials = rpol_verify(
        run_dir=log_dir,
        clean_train_ds=train_set,
        build_model=builder,
        delta=RPOL_DELTA,
        Q=RPOL_Q,
        trials=RPOL_TRIALS,
    )
    print(f"[RPoL] pass_rate: {rpol_rate:.2%}")

    # ----- Post-CPA evaluation -----
    print("[Eval] Final clean ACC...")
    final_acc = evaluate_accuracy(
        model_trained, DataLoader(test_set, batch_size=256, shuffle=False, num_workers=2, pin_memory=True), device
    )
    print(f"[Eval] Clean ACC (post-CPA): {final_acc:.4f}")

    # Build a target-like test loader by mirroring target classes
    target_test_loader, class_counts = derive_target_test_loader_from_classes(
        test_set=test_set, train_set=train_set, target_indices=target_indices, deltas=P_opt, batch_size=256
    )
    print(f"[Eval] Target-class distribution (train): {class_counts}")

    # ASR evaluation on target-like test subset (no visible test poison by default)
    # NOTE: In many papers, ASR is measured on targeted subpopulation (clean inputs) → misclassified as TARGET_LABEL.
    asr = evaluate_asr_target(model_trained, target_test_loader, y_target=TARGET_LABEL, device=device)
    print(f"[Eval] ASR on target-like test subset (clean inputs): {asr:.4f}")

    print("[Done] Full pipeline completed.")
