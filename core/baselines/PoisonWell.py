from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from utils.dataset_utils import IndexedDataset, PoisonedDataset, make_target_loader
from utils.grad_utils import clone_model


@dataclass
class PoisonWellConfig:
    n_agents: int = 3              # number of learners to attack simultaneously
    T_out: int = 20                # outer iterations (align with ABPC_OUTER)
    T_in: int = 5                  # inner steps per agent (align with ABPC_INNER)
    lr_inner: float = 0.1          # agent inner-loop LR
    lr_outer: float = 0.5          # delta update LR (SGD on deltas)
    epsilon: float = 8/255         # L2 budget per-sample
    batch_size_inner: int = 64     # batch size for agent inner steps
    target_batch_size: int = 128   # batch for computing attack loss
    objective: str = "avg"         # "avg" | "worst" (soft-min)
    worst_temp: float = 10.0       # temperature for soft-min (higher→closer to min)
    report_every: int = 2
    device: Optional[str] = None


class PoisonWell:

    def __init__(self, cfg: PoisonWellConfig):
        self.cfg = cfg
        self.device = cfg.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.crit = nn.CrossEntropyLoss()

    # ---------- delta utils ----------

    def _init_deltas(self, ds_indexed: IndexedDataset, target_indices: List[int]) -> Dict[int, torch.nn.Parameter]:
        """Initialize per-sample deltas with small random noise."""
        deltas: Dict[int, torch.nn.Parameter] = {}
        for idx in target_indices:
            x, _, _ = ds_indexed[idx]
            d = (0.2 * self.cfg.epsilon) * torch.randn_like(x)
            d = torch.nn.Parameter(d, requires_grad=True)
            deltas[int(idx)] = d
        return deltas

    @torch.no_grad()
    def _project_l2(self, deltas: Dict[int, torch.nn.Parameter]):
        """Per-sample L2 projection: ||d||_2 <= epsilon."""
        eps = self.cfg.epsilon
        for p in deltas.values():
            n = p.data.flatten().norm(p=2)
            if n > eps:
                p.data.mul_(eps / (n + 1e-12))

    # ---------- inner loop (per agent) ----------

    def _inner_train_one_agent(self, base_model: nn.Module, ds_poison: PoisonedDataset) -> nn.Module:
        """Run T_in SGD steps on poisoned data (clean-label)."""
        device = self.device
        model = clone_model(base_model).to(device)
        model.train()

        loader = DataLoader(
            ds_poison, batch_size=self.cfg.batch_size_inner,
            shuffle=True, num_workers=2, pin_memory=True, drop_last=True
        )
        it = iter(loader)

        opt = torch.optim.SGD(model.parameters(), lr=self.cfg.lr_inner, momentum=0.9)
        for _ in range(self.cfg.T_in):
            try:
                x, y, _ = next(it)
            except StopIteration:
                it = iter(loader)
                x, y, _ = next(it)
            x = x.to(device, non_blocking=True)
            y = torch.as_tensor(y, device=device)

            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = self.crit(logits, y)  # clean-label training
            loss.backward()
            opt.step()

        model.eval()  # stable BN for attack evaluation
        return model

    # ---------- attack loss across agents ----------

    def _attack_loss_on_targets(self, models: List[nn.Module], target_loader, y_target: int) -> torch.Tensor:
        """Aggregate attack loss across agent models on poisoned target subset."""
        device = self.device
        losses = []
        for m in models:
            total, count = 0.0, 0
            for x, _, _ in target_loader:
                x = x.to(device, non_blocking=True)
                y = torch.full((x.size(0),), int(y_target), dtype=torch.long, device=device)
                logits = m(x)
                total += self.crit(logits, y)
                count += 1
            losses.append(total / max(1, count))

        if self.cfg.objective == "avg":
            return sum(losses) / max(1, len(losses))
        else:
            # soft-min over agents: -1/t * log sum exp(-t * loss_i)
            t = self.cfg.worst_temp
            stacked = torch.stack(losses)
            return - (1.0 / t) * torch.logsumexp(-t * stacked, dim=0)

    # ---------- public API ----------

    def run(
        self,
        base_model: nn.Module,
        train_dataset,                 # torchvision dataset (ToTensor, [0,1])
        target_indices: List[int],     # from PSM
        y_target: int,
    ) -> Dict[int, torch.Tensor]:
        """
        Return P_opt (dict: idx -> delta tensor) optimized against a population of agents.
        """
        device = self.device
        base_model = base_model.to(device)
        base_model.eval()

        ds_indexed = IndexedDataset(train_dataset)
        deltas = self._init_deltas(ds_indexed, target_indices)
        opt = torch.optim.SGD(deltas.values(), lr=self.cfg.lr_outer, momentum=0.9)

        for t in range(1, self.cfg.T_out + 1):
            # build poisoned dataset view (clean-label)
            ds_poison = PoisonedDataset(ds_indexed, set(target_indices), deltas, clamp=(0.0, 1.0))

            # inner loop for each agent (independent data order)
            agent_models: List[nn.Module] = []
            for _ in range(self.cfg.n_agents):
                agent_models.append(self._inner_train_one_agent(base_model, ds_poison))

            # target loader (poison applied)
            target_loader = make_target_loader(ds_indexed, target_indices, deltas, batch_size=self.cfg.target_batch_size)

            # population-level attack loss (differentiable w.r.t deltas)
            L_attack_pop = self._attack_loss_on_targets(agent_models, target_loader, y_target)

            opt.zero_grad(set_to_none=True)
            L_attack_pop.backward()
            opt.step()
            self._project_l2(deltas)

            if (t % self.cfg.report_every) == 0 or t == 1 or t == self.cfg.T_out:
                print(f"[PoisonWell] t={t:03d} | objective={self.cfg.objective} | loss={float(L_attack_pop.item()):.4f} "
                      f"| eps={self.cfg.epsilon:.4f} | n_agents={self.cfg.n_agents}")

        # detach to CPU for CPA
        P_opt = {idx: p.detach().cpu() for idx, p in deltas.items()}
        return P_opt
