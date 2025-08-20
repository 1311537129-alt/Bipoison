import math
from typing import Dict, List, Tuple, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from utils.dataset_utils import IndexedDataset, PoisonedDataset
from utils.grad_utils import flat_norm2


def make_square_mask(ch: int, h: int, w: int, side: int, loc: str = "br") -> torch.Tensor:
    """Binary mask with a side x side square at loc: tl/tr/bl/br."""
    m = torch.zeros((ch, h, w))
    i0 = h - side if loc[0] == "b" else 0
    j0 = w - side if loc[1] == "r" else 0
    m[:, i0:i0 + side, j0:j0 + side] = 1.0
    return m  # float tensor in {0,1}

class Gao2023CLBConfig:
    """Config aligned with ABPC/CPA hyperparams where possible."""
    def __init__(
        self,
        T_out: int = 50,          # outer steps to optimize the trigger
        lr_outer: float = 0.5,    # learning rate for trigger
        epsilon: float = 8/255,   # L2 budget for the trigger (image space)
        patch_side: int = 4,      # side length (pixels) on CIFAR-10 (32x32)
        patch_loc: str = "br",    # "tl"|"tr"|"bl"|"br"
        batch_size: int = 128,    # batch for optimizing trigger
        report_every: int = 5,
        device: Optional[str] = None,
    ):
        self.T_out = T_out
        self.lr_outer = lr_outer
        self.epsilon = epsilon
        self.patch_side = patch_side
        self.patch_loc = patch_loc
        self.batch_size = batch_size
        self.report_every = report_every
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")


class CleanLabelBackdoorGao2023:
    def __init__(self, cfg: Gao2023CLBConfig):
        self.cfg = cfg

    def _init_trigger(self, sample_shape: Tuple[int, int, int]) -> Tuple[torch.nn.Parameter, torch.Tensor]:
        """Create learnable full-image delta and a fixed binary mask patch."""
        c, h, w = sample_shape
        trig = torch.zeros((c, h, w), device=self.cfg.device, requires_grad=True)
        mask = make_square_mask(c, h, w, side=self.cfg.patch_side, loc=self.cfg.patch_loc).to(self.cfg.device)
        return torch.nn.Parameter(trig), mask

    @torch.no_grad()
    def _project_l2(self, p: torch.nn.Parameter, eps: float):
        """Project full-image trigger to L2 ball of radius eps."""
        n = p.data.flatten().norm(p=2)
        if n > eps:
            p.data.mul_(eps / (n + 1e-12))

    def optimize_trigger(
        self,
        base_model: nn.Module,
        train_dataset,                 # torchvision dataset (ToTensor, [0,1])
        target_indices: List[int],     # chosen by PSM or any selector
        y_target: int,
    ) -> torch.Tensor:

        device = self.cfg.device
        model = base_model.to(device)
        model.eval()  # use eval for stable BN

        ds_idx = IndexedDataset(train_dataset)
        # Peek one sample to set shapes
        x0, y0, _ = ds_idx[target_indices[0]]
        trig, mask = self._init_trigger(tuple(x0.shape))
        optim = torch.optim.SGD([trig], lr=self.cfg.lr_outer, momentum=0.9)

        # Build a loader over the target subset (clean inputs)
        keep = target_indices
        sub = torch.utils.data.Subset(ds_idx, keep)
        loader = DataLoader(sub, batch_size=self.cfg.batch_size, shuffle=True, num_workers=2, pin_memory=True, drop_last=False)

        criterion = nn.CrossEntropyLoss()

        # Outer loop: push predictions with trigger → y_target
        for t in range(1, self.cfg.T_out + 1):
            total_loss, total_batches = 0.0, 0
            for x, _, _ in loader:
                x = x.to(device, non_blocking=True)
                # apply masked trigger
                x_p = (x + trig * mask).clamp(0.0, 1.0)
                y = torch.full((x.size(0),), int(y_target), dtype=torch.long, device=device)

                optim.zero_grad(set_to_none=True)
                logits = model(x_p)
                loss = criterion(logits, y)
                loss.backward()
                optim.step()

                # project to L2-ball (global)
                self._project_l2(trig, self.cfg.epsilon)

                total_loss += float(loss.item())
                total_batches += 1

            if (t % self.cfg.report_every) == 0 or t == 1 or t == self.cfg.T_out:
                avg = total_loss / max(1, total_batches)
                nrm = float(trig.data.flatten().norm(p=2).item())
                print(f"[Gao2023-CLB] t={t:03d} | attack_loss={avg:.4f} | ||trigger||_2={nrm:.5f}")

        # Return the masked trigger used at training time
        return (trig.detach() * mask).cpu()  # apply mask here for clarity

    def build_P_opt(self, trigger_delta: torch.Tensor, target_indices: List[int]) -> Dict[int, torch.Tensor]:
        """Map every target sample index to the same shared trigger."""
        return {int(idx): trigger_delta.clone() for idx in target_indices}
