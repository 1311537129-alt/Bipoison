import math
import torch
import torch.nn as nn
from typing import Dict, List, Tuple, Iterable, Set

from utils.grad_utils import (
    clone_model, sgd_update, loss_and_grads, flat_norm2, param_distance, to_device_batch
)
from utils.dataset_utils import IndexedDataset, PoisonedDataset, make_aligned_loaders, make_target_loader

class ABPC:
    def __init__(
        self,
        T_out: int = 50,
        T_in: int = 10,
        lr_inner: float = 0.1,
        lr_outer: float = 1e-1,
        mu: float = 0.5,
        lambda_step: float = 1.0,
        lambda_final: float = 1.0,
        tau: float = 1e-2,
        epsilon: float = 8.0 / 255.0,
        batch_size_inner: int = 64,
        target_batch_size: int = 128,
        device: str = None,
    ):
        self.T_out = T_out
        self.T_in = T_in
        self.lr_inner = lr_inner
        self.lr_outer = lr_outer
        self.mu = mu
        self.lambda_step = lambda_step
        self.lambda_final = lambda_final
        self.tau = tau
        self.epsilon = epsilon
        self.batch_size_inner = batch_size_inner
        self.target_batch_size = target_batch_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.criterion = nn.CrossEntropyLoss()

    def _init_deltas(
        self,
        indexed_ds: IndexedDataset,
        target_indices: List[int],
        scale: float = 0.2,
    ) -> Dict[int, torch.nn.Parameter]:
        """Init per-sample perturbation with small random noise."""
        deltas: Dict[int, torch.nn.Parameter] = {}
        for idx in target_indices:
            # Peek one tensor to get shape
            x, y, _ = indexed_ds[idx]
            delta = torch.randn_like(x) * (scale * self.epsilon)
            delta = torch.nn.Parameter(delta, requires_grad=True)
            deltas[idx] = delta
        return deltas

    @torch.no_grad()
    def _project_deltas_l2(self, deltas: Dict[int, torch.nn.Parameter], eps: float):
        """Per-sample L2 projection: ||delta||_2 <= eps."""
        for p in deltas.values():
            n = p.data.flatten().norm(p=2)
            if n > eps:
                p.data.mul_(eps / (n + 1e-12))

    def _aligned_inner_loop(
        self,
        model_clean: nn.Module,
        model_p: nn.Module,
        clean_loader,
        poison_loader,
    ) -> Tuple[torch.Tensor, torch.Tensor, nn.Module]:
     
        device = self.device
        crit = self.criterion

        L_align_val = 0.0
        L_dev_step_val = 0.0
        replay_snapshot = None

        it_clean = iter(clean_loader)
        it_poison = iter(poison_loader)

        for _ in range(self.T_in):
            x_c, y_c, _ = next(it_clean)
            x_p, y_p, _ = next(it_poison)
            x_c, y_c = to_device_batch(x_c, y_c, device)
            x_p, y_p = to_device_batch(x_p, y_p, device)

            # Clean grads on model_clean
            _, g_clean = loss_and_grads(model_clean, x_c, y_c, crit, create_graph=False)

            # Replay grads on model_p (clean data)
            _, g_rep = loss_and_grads(model_p, x_c, y_c, crit, create_graph=False)

            # Poison grads on model_p (poisoned data)
            _, g_poi = loss_and_grads(model_p, x_p, y_p, crit, create_graph=False)

            # Update model_clean
            sgd_update(model_clean, g_clean, self.lr_inner)

            # Build replay snapshot: one clean step on current model_p
            model_p_replay = clone_model(model_p)
            sgd_update(model_p_replay, g_rep, self.lr_inner)

            # Mixed grad for poison step
            mixed = [gp + 2.0 * self.mu * (gp - gr) for gp, gr in zip(g_poi, g_rep)]

            # Align loss (metric only)
            L_align_val += float(flat_norm2([m - r for m, r in zip(mixed, g_rep)]).item() ** 2)

            # Update model_p with mixed grad
            sgd_update(model_p, mixed, self.lr_inner)

            # Deviation between model_p and replay snapshot (metric only)
            dev = float(param_distance(model_p, model_p_replay).item())
            if dev > self.tau:
                L_dev_step_val += self.lambda_step * ((dev - self.tau) ** 2)

            # Keep last replay snapshot for outer metrics
            replay_snapshot = model_p_replay

        return torch.tensor(L_align_val), torch.tensor(L_dev_step_val), replay_snapshot

    def _attack_loss_on_targets(
        self,
        model_p: nn.Module,
        target_loader,
        y_target: int,
    ) -> torch.Tensor:
        """Cross-entropy on poisoned target subset toward y_target."""
        device = self.device
        crit = self.criterion
        total = 0.0
        count = 0
        for x, _, _ in target_loader:
            x = x.to(device, non_blocking=True)
            y = torch.full((x.size(0),), int(y_target), dtype=torch.long, device=device)
            logits = model_p(x)
            loss = crit(logits, y)
            total += loss
            count += 1
        return total / max(count, 1)

    def run(
        self,
        base_model: nn.Module,
        train_dataset,                 # raw torchvision dataset (returns (x,y))
        target_indices: List[int],     # from PSM
        y_target: int,
        report_every: int = 5,
    ) -> Dict[int, torch.Tensor]:
        """
        Run ABPC and return optimized deltas P_opt: {idx: tensor}.
        """
        device = self.device
        base_model = base_model.to(device)
        base_model.eval()  # freeze BN stats; grads still allowed

        # Wrap dataset with indices and build deltas
        ds_indexed = IndexedDataset(train_dataset)
        deltas = self._init_deltas(ds_indexed, target_indices, scale=0.2)

        # Optimizer over deltas
        opt = torch.optim.SGD(deltas.values(), lr=self.lr_outer, momentum=0.9)

        for t in range(1, self.T_out + 1):
            # Build poisoned dataset view and aligned loaders for inner steps
            ds_poison = PoisonedDataset(ds_indexed, set(target_indices), deltas)
            clean_loader, poison_loader = make_aligned_loaders(
                ds_indexed, ds_poison, batch_size=self.batch_size_inner, total_batches=self.T_in
            )

            # Clone two models for trajectories
            theta_c = clone_model(base_model).to(device)
            theta_p = clone_model(base_model).to(device)

            # Inner loop (metrics only for L_align/L_dev_step)
            L_align, L_dev_step, theta_p_replay = self._aligned_inner_loop(
                theta_c, theta_p, clean_loader, poison_loader
            )

            # Final deviation (metric only)
            final_dev = float(param_distance(theta_p, theta_c).item())
            L_dev_final = self.lambda_final * max(0.0, (final_dev - self.tau)) ** 2

            # Attack loss on poisoned target subset (drives gradients on deltas)
            target_loader = make_target_loader(
                ds_indexed, target_indices, deltas, batch_size=self.target_batch_size
            )
            L_attack = self._attack_loss_on_targets(theta_p, target_loader, y_target)

            # Combine loss: only L_attack contributes gradients to deltas (first-order)
            # Metrics are detached to avoid expensive higher-order graphs.
            L_outer = L_attack + 0.0 * (L_align.detach() + torch.tensor(L_dev_step).detach() + torch.tensor(L_dev_final).detach())

            opt.zero_grad(set_to_none=True)
            L_outer.backward()
            opt.step()

            # Project deltas: per-sample L2 <= epsilon
            self._project_deltas_l2(deltas, self.epsilon)

            if (t % report_every) == 0 or t == 1 or t == self.T_out:
                print(f"[ABPC] iter={t:03d} | L_attack={float(L_attack.item()):.4f} "
                      f"| L_align(m)={float(L_align.item()):.2f} | L_dev_step(m)={float(L_dev_step):.2f} "
                      f"| L_dev_final(m)={float(L_dev_final):.2f} | eps={self.epsilon:.4f}")

        # Return detached tensors
        P_opt = {idx: p.detach().cpu() for idx, p in deltas.items()}
        return P_opt
