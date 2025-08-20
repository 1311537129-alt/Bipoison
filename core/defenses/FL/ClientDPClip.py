import os, time, json, copy, math, random
from dataclasses import dataclass, asdict
from typing import Optional, List, Dict, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from Bipoison.core.Assimilation import CPAConfig, set_global_seed, build_scheduler, FixedOrderSampler
from Bipoison.utils.dataset_utils import IndexedDataset, PoisonedDataset


# ---------- helpers: param flattening ----------

def _trainable_params(m: nn.Module):
    return [p for p in m.parameters() if p.requires_grad]

def _flatten_grads(m: nn.Module) -> torch.Tensor:
    flats = []
    for p in _trainable_params(m):
        g = p.grad if p.grad is not None else torch.zeros_like(p)
        flats.append(g.detach().flatten())
    return torch.cat(flats, dim=0)

def _zero_grads(m: nn.Module):
    for p in _trainable_params(m):
        p.grad = None

def _assign_flat_grad(m: nn.Module, gflat: torch.Tensor):
    off = 0
    for p in _trainable_params(m):
        n = p.numel()
        p.grad = gflat[off:off+n].view_as(p).to(p.device).clone()
        off += n

# ---------- clipping strategies ----------

@dataclass
class ClientDPClipConfig:
    n_clients: int = 8                # clients per global step
    client_bs: int = 16               # samples per client update
    sample_frac: float = 1.0          # fraction of clients active per step
    clip_C: float = 1.0               # clipping bound (L2 on flattened grad)
    noise_multiplier: float = 1.0     # Gaussian noise multiplier sigma
    mode: str = "replayable"          # "replayable" | "strict"
    # adaptive clipping
    adapt: str = "none"               # "none" | "percentile"
    adapt_percentile: float = 0.8     # percentile for norms in current round
    adapt_ema_beta: float = 0.5       # EMA towards current percentile
    clip_min: float = 1e-3
    clip_max: float = 1e3
    # RNG seeds (for determinism / noise)
    seed_clients: int = 1234
    seed_noise: int = 2025
    report_every: int = 50

class CPAClientDPClip:
    """
    Federated-style client-level DP training with clipping (ICML'22):
    - Each global step aggregates m client gradients: clip to ||g_i||<=C, then average and add Gaussian noise.
    - Replayable mode: fixed data order + fixed RNG => PoL/RPoL friendly.
    - Strict mode: approximate random client sampling (breaks perfect replay).
    """

    def __init__(self, cfg: CPAConfig, dp: ClientDPClipConfig, device: Optional[str] = None):
        self.cfg = cfg
        self.dp = dp
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.crit = nn.CrossEntropyLoss()

    # -- adaptive clipping bound update (percentile + EMA) --
    @staticmethod
    def _update_C(prev_C: float, norms: torch.Tensor, q: float, beta: float, cmin: float, cmax: float) -> float:
        if norms.numel() == 0:
            return prev_C
        qv = torch.quantile(norms.detach().cpu(), q).item()
        C_new = (1.0 - beta) * prev_C + beta * qv
        return float(max(cmin, min(cmax, C_new)))

    def run(
        self,
        base_model: nn.Module,
        clean_train_ds,
        test_loader: Optional[DataLoader],
        target_indices: List[int],
        P_opt: Dict[int, torch.Tensor],
        y_target: Optional[int] = None,
        log_name: str = "run_clientdp",
    ):
        # seeds: data order + noise independence
        set_global_seed(self.cfg.seed, self.cfg.deterministic)
        torch.manual_seed(self.dp.seed_noise)
        random.seed(self.dp.seed_clients)

        device = self.device
        model = copy.deepcopy(base_model).to(device)
        model.train()

        # poisoned view
        ds_idx = IndexedDataset(clean_train_ds)
        deltas = {idx: P_opt[idx].detach().to(device) for idx in target_indices}
        ds_poison = PoisonedDataset(
            ds_idx, set(target_indices), deltas,
            clamp=(self.cfg.clamp_min, self.cfg.clamp_max)
        )

        # fixed global order (replayable)
        g = torch.Generator().manual_seed(self.cfg.seed)
        order = torch.randperm(len(ds_idx), generator=g).tolist()

        # micro loader: one "client" consumes client_bs
        loader = DataLoader(
            ds_poison,
            batch_size=self.dp.client_bs,
            sampler=FixedOrderSampler(order),
            shuffle=False,
            num_workers=0,
            pin_memory=self.cfg.pin_memory,
            drop_last=True
        )
        it = iter(loader)

        # step counts: each global step aggregates n_clients "client updates"
        steps_per_epoch = len(loader) // max(1, self.dp.n_clients)
        total_steps = steps_per_epoch * self.cfg.epochs

        opt = torch.optim.SGD(
            model.parameters(),
            lr=self.cfg.lr, momentum=self.cfg.momentum,
            weight_decay=self.cfg.weight_decay, nesterov=self.cfg.nesterov
        )
        sch = build_scheduler(opt, self.cfg.scheduler, total_steps,
                              self.cfg.warmup_steps, self.cfg.milestones, self.cfg.gamma)

        # meta + logs
        run_dir = os.path.join(self.cfg.save_dir, log_name)
        os.makedirs(run_dir, exist_ok=True)
        meta = {
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "device": self.device,
            "cfg": asdict(self.cfg),
            "clientdp": asdict(self.dp),
            "strict_dp_like": (self.dp.mode.lower() == "strict"),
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

        # clipping hyperparams
        C = float(self.dp.clip_C)
        sigma = float(self.dp.noise_multiplier)
        report_every = max(1, self.dp.report_every)

        step = 0
        while step < total_steps:
            grads = []
            norms = []

            # decide active clients this step
            n_all = self.dp.n_clients
            if self.dp.mode.lower() == "strict":
                # approximate client sampling
                n_act = max(1, int(round(n_all * self.dp.sample_frac)))
            else:
                n_act = n_all

            for _ in range(n_act):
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
                norms.append(nrm)

                scale = min(1.0, C / (nrm + 1e-12))
                gflat = gflat * scale
                grads.append(gflat.detach())

            # adaptive C update (percentile + EMA)
            if self.dp.adapt.lower() == "percentile" and len(norms) > 0:
                C = self._update_C(
                    prev_C=C,
                    norms=torch.tensor(norms),
                    q=self.dp.adapt_percentile,
                    beta=self.dp.adapt_ema_beta,
                    cmin=self.dp.clip_min,
                    cmax=self.dp.clip_max
                )

            # aggregate + add Gaussian noise (client-level)
            if len(grads) == 0:
                continue
            G = torch.stack(grads, dim=0).mean(dim=0)
            noise = torch.randn_like(G) * (sigma * C / max(1, len(grads)))
            G_priv = G + noise

            opt.zero_grad(set_to_none=True)
            _assign_flat_grad(model, G_priv.to(device))
            opt.step()
            sch.step()

            step += 1
            if (step % report_every) == 0 or step == 1 or step == total_steps:
                print(f"[ClientDP] step={step}/{total_steps} | C={C:.4f} | m={len(grads)} | sigma={sigma:.3f}")

            if (step % self.cfg.ckpt_interval_steps == 0) or (step == total_steps):
                torch.save({"step": step, "state_dict": copy.deepcopy(model.state_dict())},
                           os.path.join(run_dir, f"ckpt_step_{step:07d}.pt"))

        torch.save(copy.deepcopy(model.state_dict()), os.path.join(run_dir, "final_state.pt"))
        print(f"[ClientDP] Done. Saved logs to: {run_dir}")
        return model, run_dir
