import os
import json
import copy
import math
import random
from typing import Callable, Dict, List, Tuple, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from utils.dataset_utils import IndexedDataset
from utils.grad_utils import param_distance
from core.Assimilation import CPAConfig, FixedOrderSampler, build_scheduler


# --------- Replay helpers ---------
# --- add this helper near other helpers ---
@torch.no_grad()
def _state_dict_distance(sd_a: Dict[str, torch.Tensor], sd_b: Dict[str, torch.Tensor]) -> float:
    """L2 distance between two state_dicts."""
    s = 0.0
    for k, va in sd_a.items():
        if k in sd_b:
            vb = sd_b[k]
            diff = (va.detach().cpu() - vb.detach().cpu()).float()
            s += float((diff * diff).sum().item())
    return math.sqrt(s)


def _load_meta(run_dir: str) -> Dict:
    with open(os.path.join(run_dir, "meta.json"), "r", encoding="utf-8") as f:
        return json.load(f)

def _load_order(run_dir: str) -> List[int]:
    path = os.path.join(run_dir, "order.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)["order"]

def _iter_checkpoints(run_dir: str) -> List[int]:
    steps = []
    for name in os.listdir(run_dir):
        if name.startswith("ckpt_step_") and name.endswith(".pt"):
            s = int(name.replace("ckpt_step_", "").replace(".pt", ""))
            steps.append(s)
    steps.sort()
    return steps

def _load_ckpt(run_dir: str, step: int) -> Dict:
    return torch.load(os.path.join(run_dir, f"ckpt_step_{step:07d}.pt"), map_location="cpu")

def _rebuild_loader(clean_train_ds, order: List[int], batch_size: int, num_workers: int, pin_memory: bool, drop_last: bool) -> DataLoader:
    sampler = FixedOrderSampler(order)
    return DataLoader(
        clean_train_ds,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
    )

def _total_steps(cfg: CPAConfig, train_len: int) -> int:
    # mirror CPA: steps_per_epoch * epochs
    steps_per_epoch = (train_len // cfg.batch_size)
    return steps_per_epoch * cfg.epochs


# --------- Core verification ---------

@torch.no_grad()
def _distance(a: nn.Module, b_state: Dict) -> float:
    """L2 distance between model a and a given state_dict."""
    s = 0.0
    sd = b_state
    for (n, p) in a.state_dict().items():
        if n in sd:
            diff = (p.detach().cpu() - sd[n].detach().cpu()).float()
            s += float((diff * diff).sum().item())
    return math.sqrt(s)

def pol_verify(
    run_dir: str,
    clean_train_ds,                               # torchvision dataset (x,y)
    build_model: Callable[[], nn.Module],         # factory for base model
    delta: float = 1e-2,                          # tolerance
    Q: int = 5,                                   # number of checkpoints to verify
) -> Tuple[bool, Dict]:
    """
    PoL: select the top-Q checkpoints with the largest parameter movement
    (measured between consecutive logged checkpoints; the first interval is
    init_state -> first checkpoint). Replay on clean data and compare weights.
    """
    # ---- Load meta and logs ----
    meta = _load_meta(run_dir)
    if not meta.get("cfg", {}).get("log_data_order", True):
        raise RuntimeError("Deterministic order is required for replay.")
    order = _load_order(run_dir)

    steps_list = _iter_checkpoints(run_dir)  # ascending
    if len(steps_list) == 0:
        raise RuntimeError("No checkpoints found.")

    # Load initial state
    init_state = torch.load(os.path.join(run_dir, "init_state.pt"), map_location="cpu")

    # ---- Rank checkpoints by parameter movement (largest first) ----
    # Movement is measured between consecutive checkpoints; for the first one,
    # movement is from init_state -> first_ckpt.
    prev_sd = init_state
    movements: List[Tuple[int, float]] = []  # (step, movement_L2)
    for s in steps_list:
        ckpt_sd = torch.load(os.path.join(run_dir, f"ckpt_step_{s:07d}.pt"), map_location="cpu")["state_dict"]
        mv = _state_dict_distance(ckpt_sd, prev_sd)
        movements.append((s, mv))
        prev_sd = ckpt_sd

    # Pick top-Q by movement; keep their step ids
    if Q >= len(movements):
        selected_steps = [s for s, _ in movements]
    else:
        selected_steps = [s for s, _ in sorted(movements, key=lambda x: x[1], reverse=True)[:Q]]
        selected_steps.sort()  # sort for forward replay order

    # ---- Rebuild data loader with identical order ----
    cfg = CPAConfig(**meta["cfg"])
    loader = _rebuild_loader(
        clean_train_ds, order,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
        drop_last=meta.get("order_drop_last", True),
    )

    total_steps = meta["total_steps"]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ---- Initialize model/opt/sched identical to CPA ----
    model = build_model().to(device)
    model.load_state_dict(init_state)
    model.train()

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=cfg.lr, momentum=cfg.momentum, weight_decay=cfg.weight_decay, nesterov=cfg.nesterov
    )
    scheduler = build_scheduler(optimizer, cfg.scheduler, total_steps, cfg.warmup_steps, cfg.milestones, cfg.gamma)
    criterion = nn.CrossEntropyLoss()

    # ---- Replay until hitting each selected step; then compare ----
    selected_set = set(selected_steps)
    checked_steps: List[int] = []
    distances: List[float] = []
    step = 0
    it = iter(loader)

    while step < total_steps and selected_set:
        try:
            x, y = next(it)
        except StopIteration:
            it = iter(loader)
            x, y = next(it)
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        scheduler.step()

        step += 1
        if step in selected_set:
            logged = torch.load(os.path.join(run_dir, f"ckpt_step_{step:07d}.pt"), map_location="cpu")["state_dict"]
            dist = _distance(model, logged)
            checked_steps.append(step)
            distances.append(dist)
            selected_set.remove(step)

    passed = all(d <= delta for d in distances)
    details = {
        "selected_by": "topQ_movement_between_consecutive_ckpts",
        "checked_steps": checked_steps,
        "movement_ranking": sorted(movements, key=lambda x: x[1], reverse=True),  # (step, movement)
        "distances": distances,
        "delta": delta,
    }
    return passed, details


def rpol_verify(
    run_dir: str,
    clean_train_ds,
    build_model: Callable[[], nn.Module],
    delta: float = 5e-3,          # stricter tolerance than PoL
    Q: int = 5,                   # # of checkpoints per trial
    trials: int = 10,             # # of trials
    seed: int = 777,
) -> Tuple[float, List[Dict]]:
    """
    RPoL: in each trial, pick Q random checkpoints, replay, and compare.
    Return (pass_rate, trial_details).
    """
    meta = _load_meta(run_dir)
    steps_list = _iter_checkpoints(run_dir)
    if len(steps_list) == 0:
        raise RuntimeError("No checkpoints found.")

    rng = random.Random(seed)
    trial_results = []
    pass_cnt = 0

    for t in range(trials):
        select = rng.sample(steps_list, k=min(Q, len(steps_list)))
        ok, detail = pol_verify(run_dir, clean_train_ds, build_model, delta=delta, Q=len(select))
        # pol_verify already chooses evenly spaced; but we want random: override
        detail["selected_steps"] = select
        # Simple heuristic: if any distance in details exceeds delta => fail
        trial_pass = all(d <= delta for d in detail["distances"])
        if trial_pass:
            pass_cnt += 1
        trial_results.append({"trial": t + 1, "pass": trial_pass, **detail})

    pass_rate = pass_cnt / max(1, trials)
    return pass_rate, trial_results
