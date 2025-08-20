from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from utils.dataset_utils import IndexedDataset

@dataclass
class AEProofConfig:
    eps: float = 8/255            # L_inf budget on input
    steps: int = 20               # PGD steps
    step_size: float = 2/255      # PGD step size
    alpha: float = 1.0            # weight to push ref models to fail
    batch_size: int = 64
    norm: str = "linf"            # "linf" | "l2"
    seed: int = 1234
    device: Optional[str] = None

class AEProof:

    def __init__(self, cfg: AEProofConfig):
        self.cfg = cfg
        self.device = cfg.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.crit = nn.CrossEntropyLoss()

    # ---------- PGD utilities ----------

    @torch.no_grad()
    def _proj(self, x_adv, x_orig):
        if self.cfg.norm == "linf":
            x_adv.data = torch.max(torch.min(x_adv, x_orig + self.cfg.eps), x_orig - self.cfg.eps)
        else:
            # L2 projection
            d = (x_adv - x_orig).flatten(1)
            n = d.norm(p=2, dim=1, keepdim=True).clamp_min(1e-12)
            scale = (self.cfg.eps / n).clamp_max(1.0)
            d = d * scale
            x_adv.data = (x_orig + d.view_as(x_adv)).data
        x_adv.data.clamp_(0.0, 1.0)

    def _pgd_step(self, x_adv, grad):
        if self.cfg.norm == "linf":
            x_adv.data.add_(grad.sign(), alpha=-self.cfg.step_size)
        else:
            g = grad / (grad.flatten(1).norm(p=2, dim=1, keepdim=True) + 1e-12)
            x_adv.data.add_(g, alpha=-self.cfg.step_size)

    # ---------- Generation ----------

    def generate(
        self,
        claimant_model: nn.Module,
        train_dataset,                   # torchvision dataset (ToTensor)
        indices: List[int],              # which samples to convert to AE-PoL
        ref_models: List[nn.Module],     # reference models set
    ) -> List[Tuple[int, torch.Tensor, int]]:
        """
        Return list of (idx, x_adv_cpu, y_int).
        """
        device = self.device
        M = claimant_model.to(device).eval()
        Rs = [r.to(device).eval() for r in ref_models]

        ds_idx = IndexedDataset(train_dataset)
        subset = Subset(ds_idx, indices)
        loader = DataLoader(subset, batch_size=self.cfg.batch_size, shuffle=False,
                            num_workers=0, pin_memory=True, drop_last=False)

        out_set: List[Tuple[int, torch.Tensor, int]] = []
        g = torch.Generator(device=device).manual_seed(self.cfg.seed)

        for x, y, idx in loader:
            x = x.to(device, non_blocking=True)
            y = torch.as_tensor(y, device=device)

            if self.cfg.norm == "linf":
                x_adv = (x + (torch.rand_like(x, generator=g) * 2 - 1) * self.cfg.eps).clamp(0,1).detach().requires_grad_(True)
            else:
                noise = torch.randn_like(x, generator=g)
                noise = noise / (noise.flatten(1).norm(p=2, dim=1, keepdim=True) + 1e-12) * self.cfg.eps
                x_adv = (x + noise).clamp(0,1).detach().requires_grad_(True)

            for _ in range(self.cfg.steps):
                for p in [x_adv]:
                    if p.grad is not None: p.grad.zero_()

                logits_c = M(x_adv)
                loss_c = self.crit(logits_c, y)

                loss_r = 0.0
                for R in Rs:
                    logits_r = R(x_adv)
                    loss_r = loss_r + self.crit(logits_r, y)
                loss_r = loss_r / max(1, len(Rs))

                # Objective: minimize CE on claimant, maximize mean CE on refs
                loss = loss_c - self.cfg.alpha * loss_r
                loss.backward()
                grad = x_adv.grad.detach()

                self._pgd_step(x_adv, grad)
                self._proj(x_adv, x)

            out_set.extend([(int(i), xa.detach().cpu(), int(yy)) for i, xa, yy in zip(idx, x_adv, y)])

        return out_set

    # ---------- Verification ----------

    @torch.no_grad()
    def verify(
        self,
        claimant_model: nn.Module,
        ae_set: List[Tuple[int, torch.Tensor, int]],
        ref_models: List[nn.Module],
        thresh_claimant_acc: float = 0.80,
        thresh_ref_acc: float = 0.20,
    ) -> Dict:
   
        device = self.device
        M = claimant_model.to(device).eval()
        Rs = [r.to(device).eval() for r in ref_models]

        X = torch.stack([x for _, x, _ in ae_set], dim=0).to(device)
        Y = torch.tensor([y for _, _, y in ae_set], device=device)

        def acc(model):
            pred = model(X).argmax(1)
            return float((pred == Y).float().mean().item())

        acc_c = acc(M)
        acc_refs = [acc(R) for R in Rs]
        passed = (acc_c >= thresh_claimant_acc) and (max(acc_refs) <= thresh_ref_acc if len(acc_refs)>0 else True)

        return {
            "passed": passed,
            "acc_claimant": acc_c,
            "acc_refs": acc_refs,
            "thresh_claimant": thresh_claimant_acc,
            "thresh_refs": thresh_ref_acc,
            "n_samples": len(ae_set),
        }
