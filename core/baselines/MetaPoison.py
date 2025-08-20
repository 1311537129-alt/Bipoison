from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from utils.dataset_utils import IndexedDataset, PoisonedDataset
from utils.grad_utils import clone_model

# Try stateless functional call (PyTorch ≥1.13). Prefer torch.func, fallback to nn.utils.stateless.
try:
    from torch.func import functional_call as _functional_call
except Exception:
    try:
        from torch.nn.utils.stateless import functional_call as _functional_call
    except Exception:
        _functional_call = None


@dataclass
class MetaPoisonConfig:
    # Align with your ABPC defaults for fairness
    T_out: int = 20            # outer meta-iterations
    T_in: int = 5              # inner SGD unroll steps
    lr_inner: float = 0.1      # inner LR for unrolled training
    lr_outer: float = 0.5      # outer LR for deltas
    epsilon: float = 8/255     # L2 budget per-sample
    batch_size_inner: int = 64 # batch size for inner training
    target_batch_size: int = 128 # batch size for meta-loss on target (clean)
    report_every: int = 2
    device: Optional[str] = None


class MetaPoison:


    def __init__(self, cfg: MetaPoisonConfig):
        if _functional_call is None:
            raise RuntimeError(
                "functional_call is unavailable. Please use PyTorch≥1.13 or torch>=2.0. "
                "Alternatively install functorch. "
            )
        self.cfg = cfg
        self.device = cfg.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.crit = nn.CrossEntropyLoss()

    # -------- delta utils --------

    def _init_deltas(self, ds_indexed: IndexedDataset, target_indices: List[int]) -> Dict[int, torch.nn.Parameter]:
        deltas: Dict[int, torch.nn.Parameter] = {}
        for idx in target_indices:
            x, _, _ = ds_indexed[idx]
            d = (0.2 * self.cfg.epsilon) * torch.randn_like(x)
            deltas[int(idx)] = torch.nn.Parameter(d, requires_grad=True)
        return deltas

    @torch.no_grad()
    def _project_l2(self, deltas: Dict[int, torch.nn.Parameter]):
        eps = self.cfg.epsilon
        for p in deltas.values():
            n = p.data.flatten().norm(p=2)
            if n > eps:
                p.data.mul_(eps / (n + 1e-12))

    # -------- functional forward with (params, buffers) --------

    def _get_state(self, model: nn.Module):
        params = {n: p for n, p in model.named_parameters()}
        buffers = {n: b for n, b in model.named_buffers()}
        return params, buffers

    def _forward_with(self, model: nn.Module, params: Dict[str, torch.Tensor], buffers: Dict[str, torch.Tensor], x):
        # stateless forward under given params/buffers
        state = {**params, **buffers}
        return _functional_call(model, state, (x,), {})

    # -------- inner unroll (differentiable) --------

    def _unroll(self, base_model: nn.Module, ds_poison: PoisonedDataset) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """
        Unroll T_in steps of SGD on poisoned data (clean-label).
        Returns final (params, buffers) used for meta-loss.
        """
        device = self.device
        model = base_model.to(device)
        model.train()  # but stateless call will carry buffers as provided
        base_params, base_buffers = self._get_state(model)

        # clone params for graph tracking
        params = {k: v.clone().detach().requires_grad_(True) for k, v in base_params.items()}
        buffers = {k: v.clone().detach() for k, v in base_buffers.items()}  # buffers are not trainable

        loader = DataLoader(ds_poison, batch_size=self.cfg.batch_size_inner,
                            shuffle=True, num_workers=0, pin_memory=True, drop_last=True)  # num_workers=0 !!!

        it = iter(loader)
        for _ in range(self.cfg.T_in):
            try:
                x, y, _ = next(it)
            except StopIteration:
                it = iter(loader)
                x, y, _ = next(it)
            x = x.to(device, non_blocking=True)
            y = torch.as_tensor(y, device=device)

            logits = self._forward_with(model, params, buffers, x)
            loss = self.crit(logits, y)
            grads = torch.autograd.grad(loss, list(params.values()), create_graph=True)

            # SGD update in a new parameter dict (keep graph)
            params = {k: p - self.cfg.lr_inner * g for (k, p), g in zip(params.items(), grads)}

        # eval-time forward uses same buffers; BN running stats are those copied from base
        return params, buffers

    # -------- meta objective on clean target subset --------

    def _meta_loss_on_targets_clean(
        self,
        base_model: nn.Module,
        params: Dict[str, torch.Tensor],
        buffers: Dict[str, torch.Tensor],
        target_clean_loader: DataLoader,
        y_target: int,
    ) -> torch.Tensor:
        device = self.device
        model = base_model.to(device)
        total, count = 0.0, 0
        for x, _, _ in target_clean_loader:
            x = x.to(device, non_blocking=True)
            y = torch.full((x.size(0),), int(y_target), dtype=torch.long, device=device)
            logits = self._forward_with(model, params, buffers, x)
            total = total + self.crit(logits, y)
            count += 1
        return total / max(1, count)

    # -------- public API --------

    def run(
        self,
        base_model: nn.Module,
        train_dataset,                 # torchvision dataset (ToTensor, [0,1])
        target_indices: List[int],     # from PSM
        y_target: int,
    ) -> Dict[int, torch.Tensor]:
        """
        Return P_opt (dict: idx -> delta tensor) optimized via meta-learning.
        """
        device = self.device
        base_model = base_model.to(device).eval()

        ds_indexed = IndexedDataset(train_dataset)
        deltas = self._init_deltas(ds_indexed, target_indices)
        # Optimizer over deltas only
        opt = torch.optim.SGD(deltas.values(), lr=self.cfg.lr_outer, momentum=0.9)

        # Build poisoned train view (used in inner unroll) – with deltas applied
        def make_poisoned_view():
            return PoisonedDataset(ds_indexed, set(target_indices), deltas, clamp=(0.0, 1.0))

        # Build clean target loader（no deltas） for meta loss
        tgt_subset = Subset(ds_indexed, target_indices)
        target_clean_loader = DataLoader(tgt_subset, batch_size=self.cfg.target_batch_size,
                                         shuffle=False, num_workers=0, pin_memory=True, drop_last=False)  # num_workers=0 !!!

        for t in range(1, self.cfg.T_out + 1):
            ds_poison = make_poisoned_view()

            # Inner differentiable unroll on poisoned data
            params_T, buffers_T = self._unroll(base_model, ds_poison)

            # Meta loss on *clean* targets (push predictions to y_target)
            L_meta = self._meta_loss_on_targets_clean(base_model, params_T, buffers_T, target_clean_loader, y_target)

            opt.zero_grad(set_to_none=True)
            L_meta.backward()
            opt.step()
            self._project_l2(deltas)

            if (t % self.cfg.report_every) == 0 or t == 1 or t == self.cfg.T_out:
                norms = [float(v.data.flatten().norm(p=2).item()) for v in deltas.values()]
                avg_n = sum(norms) / max(1, len(norms))
                print(f"[MetaPoison] t={t:03d} | L_meta={float(L_meta.item()):.4f} | avg||delta||_2={avg_n:.5f} | eps={self.cfg.epsilon:.5f}")

        # Detach for CPA
        P_opt = {idx: p.detach().cpu() for idx, p in deltas.items()}
        return P_opt
