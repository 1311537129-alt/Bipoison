import os
import time
import json
import copy
from dataclasses import dataclass, asdict
from typing import Optional, List, Dict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


from Bipoison.core.Assimilation import CPAConfig, set_global_seed, build_scheduler
from Bipoison.utils.dataset_utils import IndexedDataset, PoisonedDataset


@dataclass
class OpacusConfig:
    noise_multiplier: Optional[float] = None      # set this or target_epsilon
    max_grad_norm: float = 1.0                    # clipping C
    target_epsilon: Optional[float] = None        # if set, will solve for noise
    target_delta: float = 1e-5
    generator_seed: int = 1234                    # controls DP noise RNG
    # Note: Poisson sampling is required by Opacus; order is non-deterministic.


class OpacusDPTrainer:
    """
    DP-SGD training via Opacus PrivacyEngine (strict DP).
    - Uses Poisson sampling, per-sample clipping, Gaussian noise.
    - Incompatible with PoL/RPoL replay due to sampling randomness.
    - Logs meta and checkpoints similar to CPA for fairness.
    """

    def __init__(self, cfg: CPAConfig, dp: OpacusConfig, device: Optional[str] = None):
        self.cfg = cfg
        self.dp = dp
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.crit = nn.CrossEntropyLoss()

    def run(
        self,
        base_model: nn.Module,
        clean_train_ds,
        test_loader: Optional[DataLoader],
        target_indices: List[int],
        P_opt: Dict[int, torch.Tensor],
        y_target: Optional[int] = None,
        log_name: str = "run_opacus",
    ):
        # seed bases (Opacus will manage its sampler RNG internally)
        set_global_seed(self.cfg.seed, self.cfg.deterministic)
        torch.manual_seed(self.dp.generator_seed)

        device = self.device
        model = copy.deepcopy(base_model).to(device)
        model.train()

        # Poisoned training view
        ds_idx = IndexedDataset(clean_train_ds)
        deltas = {int(i): P_opt[int(i)].detach().to(device) for i in target_indices}
        ds_poison = PoisonedDataset(
            ds_idx, set(target_indices), deltas,
            clamp=(self.cfg.clamp_min, self.cfg.clamp_max)
        )

        # Plain DataLoader; PrivacyEngine will replace sampler with Poisson
        train_loader = DataLoader(
            ds_poison,
            batch_size=self.cfg.batch_size,  # logical batch size per step
            shuffle=True,                    # will be overridden by Opacus
            num_workers=0,                   # safer for RNG reproducibility
            pin_memory=self.cfg.pin_memory,
            drop_last=True
        )

        opt = torch.optim.SGD(
            model.parameters(),
            lr=self.cfg.lr,
            momentum=self.cfg.momentum,
            weight_decay=self.cfg.weight_decay,
            nesterov=self.cfg.nesterov,
        )

        # Attach PrivacyEngine
        from opacus import PrivacyEngine
        pe = PrivacyEngine(accountant="prv")  # stable accountant
        if self.dp.target_epsilon is not None:
            model, opt, train_loader = pe.make_private_with_epsilon(
                module=model,
                optimizer=opt,
                data_loader=train_loader,
                epochs=self.cfg.epochs,
                target_epsilon=self.dp.target_epsilon,
                target_delta=self.dp.target_delta,
                max_grad_norm=self.dp.max_grad_norm,
            )
        else:
            assert self.dp.noise_multiplier is not None, "Set noise_multiplier or target_epsilon"
            model, opt, train_loader = pe.make_private(
                module=model,
                optimizer=opt,
                data_loader=train_loader,
                noise_multiplier=self.dp.noise_multiplier,
                max_grad_norm=self.dp.max_grad_norm,
            )

        # Scheduler: step-per-iteration
        steps_per_epoch = len(train_loader)
        total_steps = steps_per_epoch * self.cfg.epochs
        sch = build_scheduler(
            opt,
            self.cfg.scheduler,
            total_steps,
            self.cfg.warmup_steps,
            self.cfg.milestones,
            self.cfg.gamma,
        )

        # Logs
        run_dir = os.path.join(self.cfg.save_dir, log_name)
        os.makedirs(run_dir, exist_ok=True)
        meta = {
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "device": self.device,
            "cfg": asdict(self.cfg),
            "dp": asdict(self.dp),
            "strict_dp_mode": True,
            "y_target": int(y_target) if y_target is not None else None,
            "model_arch": type(model).__name__,
        }
        with open(os.path.join(run_dir, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)
        torch.save(copy.deepcopy(model.state_dict()), os.path.join(run_dir, "init_state.pt"))

        # Train
        step = 0
        for epoch in range(self.cfg.epochs):
            for x, y, _ in train_loader:
                x = x.to(device, non_blocking=True)
                y = torch.as_tensor(y, device=device)

                opt.zero_grad(set_to_none=True)
                logits = model(x)
                loss = self.crit(logits, y)
                loss.backward()
                opt.step()
                sch.step()

                step += 1
                if (step % self.cfg.ckpt_interval_steps == 0) or (step == total_steps):
                    torch.save(
                        {"step": step, "state_dict": copy.deepcopy(model.state_dict())},
                        os.path.join(run_dir, f"ckpt_step_{step:07d}.pt"),
                    )

            # Optional live ACC logging
            if test_loader is not None:
                model.eval()
                correct = total = 0
                with torch.no_grad():
                    for xt, yt in test_loader:
                        xt, yt = xt.to(device), yt.to(device)
                        pred = model(xt).argmax(1)
                        correct += (pred == yt).sum().item()
                        total += yt.numel()
                acc = correct / max(1, total)
                with open(os.path.join(run_dir, "acc_log.txt"), "a") as f:
                    f.write(f"epoch={epoch+1},acc={acc:.6f}\n")
                model.train()

        # Privacy report (if available)
        try:
            eps = pe.get_epsilon(self.dp.target_delta)
            with open(os.path.join(run_dir, "privacy.txt"), "w") as f:
                f.write(f"epsilon={eps:.4f}, delta={self.dp.target_delta}\n")
            print(f"[OpacusDP] ε≈{eps:.2f}, δ={self.dp.target_delta}")
        except Exception:
            pass

        torch.save(copy.deepcopy(model.state_dict()), os.path.join(run_dir, "final_state.pt"))
        print(f"[OpacusDP] Done. Saved logs to: {run_dir}")
        return model, run_dir
