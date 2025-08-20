import os
import time
import json
import copy
from dataclasses import dataclass, asdict
from typing import Optional, List, Dict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# absolute imports only
from Bipoison.core.Assimilation import CPAConfig, set_global_seed, build_scheduler, FixedOrderSampler
from Bipoison.utils.dataset_utils import IndexedDataset, PoisonedDataset


# -------- helpers: flatten / assign grads --------
def _trainable_params(m: nn.Module):
    return [p for p in m.parameters() if p.requires_grad]

def _flatten_grads(m: nn.Module) -> torch.Tensor:
    flats = []
    for p in _trainable_params(m):
        g = p.grad if p.grad is not None else torch.zeros_like(p)
        flats.append(g.detach().flatten())
    return torch.cat(flats, dim=0)

def _assign_flat_grad(m: nn.Module, gflat: torch.Tensor):
    off = 0
    for p in _trainable_params(m):
        n = p.numel()
        p.grad = gflat[off:off+n].view_as(p).to(p.device).clone()
        off += n

def _zero_grads(m: nn.Module):
    for p in _trainable_params(m):
        p.grad = None


# -------- config --------
@dataclass
class DPBRConfig:
    n_clients: int = 8                # client updates per global step
    client_bs: int = 16               # samples per client (micro-batch)
    clip_C: float = 1.0               # L2 clipping bound for each client update
    aggregator: str = "trimmed_mean"  # "trimmed_mean" | "median"
    trim_frac: float = 0.2            # per-side trim ratio for trimmed mean
    noise_multiplier: float = 1.0     # Gaussian noise scale σ
    mode: str = "replayable"          # "replayable" (PoL-friendly) | "strict"
    sample_frac: float = 1.0          # strict mode: active fraction of clients
    report_every: int = 100
    seed_clients: int = 1234          # RNG for client scheduling
    seed_noise: int = 2025            # RNG for Gaussian noise


class CPADPBR:
 

    def __init__(self, cfg: CPAConfig, dpbr: DPBRConfig, device: Optional[str] = None):
        self.cfg = cfg
        self.dpbr = dpbr
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.crit = nn.CrossEntropyLoss()

    # ---- robust aggregators on clipped grads ----
    @staticmethod
    def _agg_trimmed_mean(G: torch.Tensor, trim_frac: float) -> torch.Tensor:
        """
        G: [m, d] (m client grads, flattened); coordinate-wise trimmed mean.
        """
        m = G.size(0)
        s = int(trim_frac * m)
        if s * 2 >= m:
            # too much trimming -> fall back to median
            return CPADPBR._agg_median(G)
        Gs, _ = torch.sort(G, dim=0)
        return Gs[s:m - s].mean(dim=0)

    @staticmethod
    def _agg_median(G: torch.Tensor) -> torch.Tensor:
        return G.median(dim=0).values

    def _aggregate(self, grads: List[torch.Tensor]) -> torch.Tensor:
        G = torch.stack(grads, dim=0)  # [m, d]
        if self.dpbr.aggregator.lower() == "median":
            agg = self._agg_median(G)
            m_eff = G.size(0)
        else:
            agg = self._agg_trimmed_mean(G, self.dpbr.trim_frac)
            m = G.size(0)
            s = int(self.dpbr.trim_frac * m)
            m_eff = max(1, m - 2 * s)
        # Gaussian noise (engineering DP flavor, consistent with your replayable-DP)
        noise = torch.randn_like(agg) * (self.dpbr.noise_multiplier * self.dpbr.clip_C / max(1, m_eff))
        return agg + noise

    def run(
        self,
        base_model: nn.Module,
        clean_train_ds,
        test_loader: Optional[DataLoader],
        target_indices: List[int],
        P_opt: Dict[int, torch.Tensor],
        y_target: Optional[int] = None,
        log_name: str = "run_dpbr",
    ):
        # seeds
        set_global_seed(self.cfg.seed, self.cfg.deterministic)
        torch.manual_seed(self.dpbr.seed_noise)

        device = self.device
        model = copy.deepcopy(base_model).to(device)
        model.train()

        # poisoned training view
        ds_idx = IndexedDataset(clean_train_ds)
        deltas = {int(i): P_opt[int(i)].detach().to(device) for i in target_indices}
        ds_poison = PoisonedDataset(
            ds_idx, set(target_indices), deltas,
            clamp=(self.cfg.clamp_min, self.cfg.clamp_max)
        )

        # fixed data order (replayable)
        g = torch.Generator().manual_seed(self.cfg.seed)
        order = torch.randperm(len(ds_idx), generator=g).tolist()

        loader = DataLoader(
            ds_poison,
            batch_size=self.dpbr.client_bs,
            sampler=FixedOrderSampler(order),
            shuffle=False,
            num_workers=0,
            pin_memory=self.cfg.pin_memory,
            drop_last=True
        )
        it = iter(loader)

        # step accounting
        steps_per_epoch = len(loader) // max(1, self.dpbr.n_clients)
        total_steps = steps_per_epoch * self.cfg.epochs

        # optimizer & scheduler
        opt = torch.optim.SGD(
            model.parameters(),
            lr=self.cfg.lr,
            momentum=self.cfg.momentum,
            weight_decay=self.cfg.weight_decay,
            nesterov=self.cfg.nesterov
        )
        sch = build_scheduler(
            opt, self.cfg.scheduler, total_steps,
            self.cfg.warmup_steps, self.cfg.milestones, self.cfg.gamma
        )

        # logs
        run_dir = os.path.join(self.cfg.save_dir, log_name)
        os.makedirs(run_dir, exist_ok=True)
        meta = {
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "device": self.device,
            "cfg": asdict(self.cfg),
            "dpbr": asdict(self.dpbr),
            "y_target": int(y_target) if y_target is not None else None,
            "train_len": len(ds_idx),
            "order_len": len(order),
            "steps_per_epoch": steps_per_epoch,
            "total_steps": total_steps,
            "model_arch": type(model).__name__,
        }
        with open(os.path.join(run_dir, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)
        torch.save(copy.deepcopy(model.state_dict()), os.path.join(run_dir, "init_state.pt"))
        with open(os.path.join(run_dir, "order.json"), "w", encoding="utf-8") as f:
            json.dump({"order": order}, f)

        # train
        step = 0
        report_every = max(1, self.dpbr.report_every)
        C = float(self.dpbr.clip_C)

        while step < total_steps:
            grads = []
            # select active clients this step
            n_all = self.dpbr.n_clients
            if self.dpbr.mode.lower() == "strict":
                m = max(1, int(round(self.dpbr.sample_frac * n_all)))
            else:
                m = n_all

            for _ in range(m):
                try:
                    x, y, _ = next(it)
                except StopIteration:
                    it = iter(loader)
                    x, y, _ = next(it)
                x = x.to(device, non_blocking=True)
                y = torch.as_tensor(y, device=device)

                opt.zero_grad(set_to_none=True)
                _zero_grads(model)
                logits = model(x)
                loss = self.crit(logits, y)
                loss.backward()

                gflat = _flatten_grads(model)
                nrm = gflat.norm(p=2).item()
                scale = min(1.0, C / (nrm + 1e-12))
                grads.append((gflat * scale).detach())

            if len(grads) == 0:
                continue

            g_priv = self._aggregate(grads)

            opt.zero_grad(set_to_none=True)
            _assign_flat_grad(model, g_priv.to(device))
            opt.step()
            sch.step()

            step += 1
            if (step % report_every) == 0 or step == 1 or step == total_steps:
                print(f"[DPBR] step={step}/{total_steps} | clients={len(grads)} | agg={self.dpbr.aggregator} | sigma={self.dpbr.noise_multiplier:.3f}")

            if (step % self.cfg.ckpt_interval_steps == 0) or (step == total_steps):
                torch.save(
                    {"step": step, "state_dict": copy.deepcopy(model.state_dict())},
                    os.path.join(run_dir, f"ckpt_step_{step:07d}.pt")
                )

        torch.save(copy.deepcopy(model.state_dict()), os.path.join(run_dir, "final_state.pt"))
        print(f"[DPBR] Done. Saved logs to: {run_dir}")
        return model, run_dir
