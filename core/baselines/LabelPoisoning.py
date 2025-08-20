import os
import json
from typing import Dict, List, Tuple, Optional

import torch
import torch.nn as nn

from core.Assimilation import CPA, CPAConfig

def make_label_map(target_indices: List[int], y_target: int) -> Dict[int, int]:
    return {int(i): int(y_target) for i in target_indices}

class LabelPoisoningBaseline:

    def __init__(self, cfg: CPAConfig, device: Optional[str] = None):
        self.cfg = cfg
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    def run(
        self,
        base_model: nn.Module,
        clean_train_ds,                # torchvision dataset with ToTensor()
        test_loader,                   # optional ACC monitor loader
        target_indices: List[int],
        y_target: int,
        log_name: str = "label_poisoning_run",
        save_label_map: bool = True,
    ) -> Tuple[nn.Module, str]:
        # Build label map and empty deltas
        lmap = make_label_map(target_indices, y_target)
        P_opt_empty: Dict[int, torch.Tensor] = {}

        # Reuse CPA with label_map filled and no deltas
        cpa = CPA(self.cfg, device=self.device)
        model_trained, log_dir = cpa.run(
            base_model=base_model,
            clean_train_ds=clean_train_ds,
            test_loader=test_loader,
            target_indices=target_indices,
            P_opt=P_opt_empty,
            y_target=y_target,
            log_name=log_name,
            label_map=lmap,           # <-- key line: enable label flips
        )

        if save_label_map:
            os.makedirs(log_dir, exist_ok=True)
            with open(os.path.join(log_dir, "label_map.json"), "w", encoding="utf-8") as f:
                json.dump(lmap, f, indent=2)

        return model_trained, log_dir
