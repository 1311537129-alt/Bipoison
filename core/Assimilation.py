import os
import json
import math
import copy
import time
import random
import hashlib
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Sampler

from utils.dataset_utils import IndexedDataset, PoisonedDataset
from utils.grad_utils import param_distance




def set_global_seed(seed: int, deterministic: bool = True):
    """Set seeds for Python/NumPy/PyTorch."""
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False




def build_scheduler(optimizer, name: str, total_steps: int, warmup_steps: int = 0,
                    milestones: Optional[List[int]] = None, gamma: float = 0.1):
    """
    Create LR scheduler. Support: cosine, multistep, none. Warmup is linear.
    """
    name = (name or "cosine").lower()
    sched = None

    def lr_lambda_cosine(step):
        if step < warmup_steps:
            return float(step + 1) / max(1, warmup_steps)
        t = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * t))

    def lr_lambda_multistep(step):
        if step < warmup_steps:
            base = float(step + 1) / max(1, warmup_steps)
        else:
            base = 1.0
        g = 1.0
        if milestones:
            for m in milestones:
                if step >= m:
                    g *= gamma
        return base * g

    if name == "cosine":
        lr_lambda = lr_lambda_cosine
    elif name == "multistep":
        lr_lambda = lr_lambda_multistep
    else:
        lr_lambda = lambda step: 1.0  # constant

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


class FixedOrderSampler(Sampler[int]):
    """Yield a fixed list of indices. Used to freeze dataloader order."""
    def __init__(self, indices: List[int]):
        self.indices = list(indices)
    def __iter__(self):
        return iter(self.indices)
    def __len__(self):
        return len(self.indices)



@dataclass
class CPAConfig:
    # training
    epochs: int = 40
    batch_size: int = 128
    lr: float = 0.1
    momentum: float = 0.9
    weight_decay: float = 5e-4
    nesterov: bool = False

    # schedule (step unit: optimizer steps, not epochs)
    scheduler: str = "cosine"       # cosine | multistep | none
    warmup_steps: int = 0
    milestones: Optional[List[int]] = None
    gamma: float = 0.1

    # logging / verification
    ckpt_interval_steps: int = 500  # save every N steps
    save_dir: str = "./Bipoison/cpa_logs"
    log_data_order: bool = True

    # seed and determinism
    seed: int = 42
    deterministic: bool = True

    # runtime
    num_workers: int = 2
    pin_memory: bool = True
    use_amp: bool = False

    # projection of inputs after poison
    clamp_min: float = 0.0
    clamp_max: float = 1.0




def _state_dict_hash(state_dict) -> str:
    """SHA256 over concatenated parameter bytes (for quick integrity id)."""
    h = hashlib.sha256()
    for k, v in state_dict.items():
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()

def _ensure_dir(d):
    os.makedirs(d, exist_ok=True)

def _save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)



class CPA:


    def __init__(self, cfg: CPAConfig, device: Optional[str] = None):
        self.cfg = cfg
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    def _build_fixed_order(self, n_samples: int) -> List[int]:
        """Build a fixed permutation of dataset indices."""
        g = torch.Generator()
        g.manual_seed(self.cfg.seed)
        perm = torch.randperm(n_samples, generator=g).tolist()
        return perm

    def _dataloader_with_order(self, dataset, order: List[int]):
        """Wrap dataset with a fixed-order sampler."""
        sampler = FixedOrderSampler(order)
        loader = DataLoader(
            dataset,
            batch_size=self.cfg.batch_size,
            sampler=sampler,
            shuffle=False,
            num_workers=self.cfg.num_workers,
            pin_memory=self.cfg.pin_memory,
            drop_last=True,  # keep step count stable across runs
        )
        return loader

    def _build_optimizer_and_scheduler(self, model: nn.Module, total_steps: int):
        """Create SGD optimizer and scheduler."""
        opt = torch.optim.SGD(
            model.parameters(),
            lr=self.cfg.lr,
            momentum=self.cfg.momentum,
            weight_decay=self.cfg.weight_decay,
            nesterov=self.cfg.nesterov,
        )
        sch = build_scheduler(
            opt,
            name=self.cfg.scheduler,
            total_steps=total_steps,
            warmup_steps=self.cfg.warmup_steps,
            milestones=self.cfg.milestones,
            gamma=self.cfg.gamma,
        )
        return opt, sch

    def run(
        self,
        base_model: nn.Module,
        clean_train_ds,
        test_loader: Optional[DataLoader],
        target_indices: List[int],
        P_opt: Dict[int, torch.Tensor],
        y_target: Optional[int] = None,
        log_name: str = "run",
        label_map: Optional[Dict[int, int]] = None,   # <-- NEW
    ):

    
        set_global_seed(self.cfg.seed, self.cfg.deterministic)
        device = self.device
        model = copy.deepcopy(base_model).to(device)
        model.train()
        
        
        from utils.dataset_utils import (
            IndexedDataset, PoisonedDataset,
            LabelFlipDataset, CombinedPoisonedDataset
        )

        ds_indexed = IndexedDataset(clean_train_ds)
        has_deltas = (P_opt is not None) and (len(P_opt) > 0)
        has_label_flip = (label_map is not None) and (len(label_map) > 0)

        if has_deltas:
            deltas = {idx: P_opt[idx].detach().to(device) for idx in target_indices}
        else:
            deltas = {}

        if has_deltas and has_label_flip:
            ds_poisoned = CombinedPoisonedDataset(
                ds_indexed, set(target_indices), deltas, label_map,
                clamp=(self.cfg.clamp_min, self.cfg.clamp_max)
            )
        elif has_label_flip and not has_deltas:
            ds_poisoned = LabelFlipDataset(ds_indexed, label_map)
        else:
            ds_poisoned = PoisonedDataset(
                ds_indexed, set(target_indices), deltas,
                clamp=(self.cfg.clamp_min, self.cfg.clamp_max)
            )


        # Build fixed global order and loader
        global_order = self._build_fixed_order(len(ds_indexed))
        train_loader = self._dataloader_with_order(ds_poisoned, global_order)

        # Determine total steps
        steps_per_epoch = len(train_loader)
        total_steps = steps_per_epoch * self.cfg.epochs

        # Optimizer/scheduler
        optimizer, scheduler = self._build_optimizer_and_scheduler(model, total_steps)
        scaler = torch.cuda.amp.GradScaler(enabled=(self.cfg.use_amp and (self.device == "cuda")))
        criterion = nn.CrossEntropyLoss()

        # Prepare save dir and meta
        run_dir = os.path.join(self.cfg.save_dir, log_name)
        _ensure_dir(run_dir)
        meta = {
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "device": self.device,
            "cfg": asdict(self.cfg),
            "y_target": int(y_target) if y_target is not None else None,
            "train_len": len(ds_indexed),
            "order_len": len(global_order),
            "order_drop_last": True,
            "steps_per_epoch": steps_per_epoch,
            "total_steps": total_steps,
            "model_arch": type(model).__name__,
            "optimizer": {
                "name": "SGD",
                "lr": self.cfg.lr,
                "momentum": self.cfg.momentum,
                "weight_decay": self.cfg.weight_decay,
                "nesterov": self.cfg.nesterov,
            },
            "scheduler": {
                "name": self.cfg.scheduler,
                "warmup_steps": self.cfg.warmup_steps,
                "milestones": self.cfg.milestones,
                "gamma": self.cfg.gamma,
            },
            "seed": self.cfg.seed,
            "deterministic": self.cfg.deterministic,
        }

        # Save initial state (for replay)
        init_state = copy.deepcopy(model.state_dict())
        torch.save(init_state, os.path.join(run_dir, "init_state.pt"))
        meta["init_hash"] = _state_dict_hash(init_state)

        # Optionally save the exact order
        if self.cfg.log_data_order:
            _save_json({"order": global_order}, os.path.join(run_dir, "order.json"))

        # Save meta.json
        _save_json(meta, os.path.join(run_dir, "meta.json"))

        # Training loop with ckpt logging
        step = 0
        losses = []
        acc_monitor = []

        for epoch in range(self.cfg.epochs):
            for batch in train_loader:
                x, y, _ = batch
                x = x.to(device, non_blocking=True)
                y = torch.as_tensor(y, device=device)

                optimizer.zero_grad(set_to_none=True)
                if scaler.is_enabled():
                    with torch.cuda.amp.autocast():
                        logits = model(x)
                        loss = criterion(logits, y)
                    scaler.scale(loss).step(optimizer)
                    scaler.update()
                else:
                    logits = model(x)
                    loss = criterion(logits, y)
                    loss.backward()
                    optimizer.step()

                # step scheduler per iteration
                scheduler.step()

                step += 1
                losses.append(float(loss.item()))

                # Save checkpoint at intervals
                if step % self.cfg.ckpt_interval_steps == 0 or step == total_steps:
                    ckpt = {
                        "step": step,
                        "epoch": epoch,
                        "loss": float(loss.item()),
                        "state_dict": copy.deepcopy(model.state_dict()),
                    }
                    torch.save(ckpt, os.path.join(run_dir, f"ckpt_step_{step:07d}.pt"))

                # Optional: quick ACC monitor on clean test (cheap, not for verification)
                if (test_loader is not None) and (step % (self.cfg.ckpt_interval_steps * 2) == 0):
                    model.eval()
                    correct, total = 0, 0
                    with torch.no_grad():
                        for xt, yt in test_loader:
                            xt = xt.to(device, non_blocking=True)
                            yt = yt.to(device, non_blocking=True)
                            pred = model(xt).argmax(1)
                            correct += (pred == yt).sum().item()
                            total += yt.numel()
                    acc = correct / max(1, total)
                    acc_monitor.append((step, acc))
                    model.train()

                if step >= total_steps:
                    break
            if step >= total_steps:
                break

        # Save final
        final_state = copy.deepcopy(model.state_dict())
        torch.save(final_state, os.path.join(run_dir, "final_state.pt"))
        _save_json({"losses": losses, "acc_monitor": acc_monitor},
                   os.path.join(run_dir, "train_stats.json"))

        print(f"[CPA] Done. Saved logs to: {run_dir}")
        return model, run_dir
