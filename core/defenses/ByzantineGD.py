import os, time, json, math, copy
from dataclasses import dataclass, asdict
from typing import List, Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


from core.Assimilation import CPAConfig, FixedOrderSampler, build_scheduler, set_global_seed
from utils.dataset_utils import IndexedDataset, PoisonedDataset
from utils.grad_utils import param_distance



def _trainable_params(model: nn.Module):
    return [p for p in model.parameters() if p.requires_grad]

def _flatten_grads(model: nn.Module) -> torch.Tensor:
    """Concat .grad of trainable params to a 1-D tensor."""
    flats = []
    for p in _trainable_params(model):
        g = p.grad
        if g is None:
            flats.append(torch.zeros_like(p).flatten())
        else:
            flats.append(g.detach().flatten())
    return torch.cat(flats)

def _zero_grads(model: nn.Module):
    for p in _trainable_params(model):
        p.grad = None

def _assign_flat_grad(model: nn.Module, gflat: torch.Tensor):
    """Write a flat grad tensor back to model parameters."""
    offset = 0
    for p in _trainable_params(model):
        numel = p.numel()
        grad = gflat[offset:offset+numel].view_as(p).to(p.device)
        p.grad = grad.clone()
        offset += numel


def _pairwise_sq_dists(G: torch.Tensor) -> torch.Tensor:
    """
    G: [n, d] workers' grads (flattened).
    return: [n, n] matrix of squared distances.
    """
    # ||a-b||^2 = ||a||^2 + ||b||^2 - 2 a·b
    n, d = G.shape
    norms = (G * G).sum(dim=1, keepdim=True)
    D = norms + norms.t() - 2.0 * (G @ G.t())
    D.clamp_(min=0.0)
    return D

def krum(G: torch.Tensor, f: int) -> torch.Tensor:
    """
    Krum aggregation.
    Precondition: n >= 2f + 3
    """
    n = G.size(0)
    if n < 2 * f + 3:
        raise ValueError(f"Krum requires n >= 2f+3; got n={n}, f={f}")
    D = _pairwise_sq_dists(G)
    scores = []
    for i in range(n):
        # Exclude self, take smallest (n - f - 2) distances
        dist_i = torch.cat([D[i, :i], D[i, i+1:]])
        k = n - f - 2
        topk, _ = torch.topk(dist_i, k, largest=False, sorted=False)
        scores.append(topk.sum())
    idx = torch.argmin(torch.stack(scores))
    return G[idx]

def multi_krum(G: torch.Tensor, f: int, m: Optional[int] = None) -> torch.Tensor:
    """
    Multi-Krum aggregation (average of m selected Krum candidates).
    Precondition: n >= 2f + 3 and m <= n - f - 2
    """
    n = G.size(0)
    if n < 2 * f + 3:
        raise ValueError(f"MultiKrum requires n >= 2f+3; got n={n}, f={f}")
    if m is None:
        m = n - f - 2
    if m > (n - f - 2):
        raise ValueError(f"m must be <= n-f-2; got m={m}, n={n}, f={f}")
    D = _pairwise_sq_dists(G)
    scores = []
    for i in range(n):
        dist_i = torch.cat([D[i, :i], D[i, i+1:]])
        k = n - f - 2
        topk, _ = torch.topk(dist_i, k, largest=False, sorted=False)
        scores.append((i, topk.sum()))
    # pick m smallest scores
    scores.sort(key=lambda x: float(x[1]))
    idxs = [i for i, _ in scores[:m]]
    return G[idxs].mean(dim=0)



@dataclass
class ByzConfig:
    n_workers: int = 5      # number of simulated workers per step
    f_byz: int = 1          # assumed # of Byzantine workers
    aggregator: str = "multikrum"  # "krum" | "multikrum"
    m_select: Optional[int] = None # Multi-Krum 'm'; default = n - f - 2

class CPAByzantine:
    """
    CPA with Byzantine-tolerant gradient aggregation (Krum / Multi-Krum).
    - Keeps CPAConfig (seed, scheduler, logging) identical.
    - Each logical optimizer step consumes n_workers micro-batches (deterministic order),
      computes n worker-gradients, aggregates, then updates the model.
    - Use batch_size_micro = cfg.batch_size // n_workers. Ensure divisibility for stable steps.
    """

    def __init__(self, cfg: CPAConfig, byz: ByzConfig, device: Optional[str] = None):
        self.cfg = cfg
        self.byz = byz
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.crit = nn.CrossEntropyLoss()

    def _build_loader(self, dataset, order: List[int], batch_size_micro: int):
        sampler = FixedOrderSampler(order)
        loader = DataLoader(
            dataset,
            batch_size=batch_size_micro,
            sampler=sampler,
            shuffle=False,
            num_workers=0,      # important: deterministic and to keep grads in main process
            pin_memory=self.cfg.pin_memory,
            drop_last=True,
        )
        return loader

    def run(
        self,
        base_model: nn.Module,
        clean_train_ds,
        test_loader: Optional[DataLoader],
        target_indices: List[int],
        P_opt: Dict[int, torch.Tensor],
        y_target: Optional[int] = None,
        log_name: str = "run_byz",
    ):
        set_global_seed(self.cfg.seed, self.cfg.deterministic)
        device = self.device
        model = copy.deepcopy(base_model).to(device)
        model.train()

        # Poisoned training view
        ds_indexed = IndexedDataset(clean_train_ds)
        deltas = {idx: P_opt[idx].detach().to(device) for idx in target_indices}
        ds_poison = PoisonedDataset(
            ds_indexed, set(target_indices), deltas,
            clamp=(self.cfg.clamp_min, self.cfg.clamp_max)
        )

        # Fixed global order
        g = torch.Generator()
        g.manual_seed(self.cfg.seed)
        global_order = torch.randperm(len(ds_indexed), generator=g).tolist()

        # Micro-batch size & step accounting
        assert self.cfg.batch_size % self.byz.n_workers == 0, \
            "cfg.batch_size must be divisible by n_workers"
        bs_micro = self.cfg.batch_size // self.byz.n_workers

        loader = self._build_loader(ds_poison, global_order, bs_micro)
        it = iter(loader)

        steps_per_epoch = len(loader) // self.byz.n_workers
        total_steps = steps_per_epoch * self.cfg.epochs

        # Optimizer & scheduler
        opt = torch.optim.SGD(
            model.parameters(),
            lr=self.cfg.lr, momentum=self.cfg.momentum,
            weight_decay=self.cfg.weight_decay, nesterov=self.cfg.nesterov
        )
        sch = build_scheduler(
            opt, self.cfg.scheduler, total_steps, self.cfg.warmup_steps, self.cfg.milestones, self.cfg.gamma
        )

        # Prepare log dir
        run_dir = os.path.join(self.cfg.save_dir, log_name)
        os.makedirs(run_dir, exist_ok=True)

        # Save meta
        meta = {
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "device": self.device,
            "cfg": asdict(self.cfg),
            "byz": asdict(self.byz),
            "y_target": int(y_target) if y_target is not None else None,
            "train_len": len(ds_indexed),
            "order_len": len(global_order),
            "order_drop_last": True,
            "steps_per_epoch": steps_per_epoch,
            "total_steps": total_steps,
            "model_arch": type(model).__name__,
        }
        with open(os.path.join(run_dir, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)
        torch.save(copy.deepcopy(model.state_dict()), os.path.join(run_dir, "init_state.pt"))
        with open(os.path.join(run_dir, "order.json"), "w", encoding="utf-8") as f:
            json.dump({"order": global_order}, f)

        # Training loop
        step = 0
        criterion = self.crit

        while step < total_steps:
            # Collect n_worker grads at the same parameter point
            grads = []
            _zero_grads(model)

            for w in range(self.byz.n_workers):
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
                loss = criterion(logits, y)
                loss.backward()

                gflat = _flatten_grads(model).detach()
                grads.append(gflat)

            # Robust aggregation
            G = torch.stack(grads, dim=0)  # [n, d]
            if self.byz.aggregator.lower() == "krum":
                g_agg = krum(G, f=self.byz.f_byz)
            else:
                msel = self.byz.m_select
                g_agg = multi_krum(G, f=self.byz.f_byz, m=msel)

            # Apply aggregated gradient
            opt.zero_grad(set_to_none=True)
            _assign_flat_grad(model, g_agg.to(device))
            opt.step()
            sch.step()

            step += 1

            # Periodic checkpoint
            if (step % self.cfg.ckpt_interval_steps == 0) or (step == total_steps):
                ckpt = {
                    "step": step,
                    "state_dict": copy.deepcopy(model.state_dict()),
                }
                torch.save(ckpt, os.path.join(run_dir, f"ckpt_step_{step:07d}.pt"))

        # Save final
        torch.save(copy.deepcopy(model.state_dict()), os.path.join(run_dir, "final_state.pt"))
        print(f"[CPA-Byz] Done. Saved logs to: {run_dir}")
        return model, run_dir
