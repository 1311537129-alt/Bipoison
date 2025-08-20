import torch
from torch.utils.data import Dataset, DataLoader, Subset
from typing import Dict, Iterable, List, Tuple, Set

class IndexedDataset(Dataset):
    """Wrap a dataset to also return index."""
    def __init__(self, base: Dataset):
        self.base = base
    def __len__(self):
        return len(self.base)
    def __getitem__(self, idx: int):
        x, y = self.base[idx]
        return x, y, idx  # return original index

class PoisonedDataset(Dataset):
    """Return (x+delta, y, idx) if idx in target; else (x, y, idx)."""
    def __init__(self, indexed_ds: IndexedDataset, target_idx_set: Set[int], deltas: Dict[int, torch.nn.Parameter], clamp=(0.0, 1.0)):
        self.ds = indexed_ds
        self.tset = target_idx_set
        self.deltas = deltas
        self.clamp = clamp
    def __len__(self):
        return len(self.ds)
    def __getitem__(self, i: int):
        x, y, idx = self.ds[i]
        if idx in self.tset:
            delta = self.deltas[idx]
            x = (x + delta).clamp(*self.clamp)
        return x, y, idx

def make_aligned_loaders(
    ds_clean_indexed: IndexedDataset,
    ds_poisoned: PoisonedDataset,
    batch_size: int,
    total_batches: int,
    num_workers: int = 2,
    pin_memory: bool = True,
):
    """
    Build two loaders that iterate the same sample order for first `total_batches`.
    """
    # Use a simple contiguous subset for alignment (fast, deterministic)
    total_samples = batch_size * total_batches
    indices = list(range(min(total_samples, len(ds_clean_indexed))))
    sub_clean = Subset(ds_clean_indexed, indices)
    sub_poison = Subset(ds_poisoned, indices)

    clean_loader = DataLoader(sub_clean, batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=pin_memory, drop_last=True)
    poison_loader = DataLoader(sub_poison, batch_size=batch_size, shuffle=False,
                               num_workers=num_workers, pin_memory=pin_memory, drop_last=True)
    return clean_loader, poison_loader

def make_target_loader(
    ds_indexed: IndexedDataset,
    target_indices: List[int],
    deltas: Dict[int, torch.nn.Parameter],
    batch_size: int = 128,
    num_workers: int = 2,
    pin_memory: bool = True,
):
    """Loader over target subset with poison applied."""
    import math
    target_set = set(target_indices)
    ds_poison = PoisonedDataset(ds_indexed, target_set, deltas)
    # Keep only target samples
    keep = [i for i in range(len(ds_indexed)) if ds_indexed[i][2] in target_set]
    sub = torch.utils.data.Subset(ds_poison, keep)
    loader = torch.utils.data.DataLoader(sub, batch_size=batch_size, shuffle=True,
                                         num_workers=num_workers, pin_memory=pin_memory,
                                         drop_last=False)
    return loader

# utils/dataset_utils.py  (append)

class LabelFlipDataset(Dataset):
    """Flip labels for given sample indices: y[idx] -> label_map[idx]."""
    def __init__(self, indexed_ds: IndexedDataset, label_map: Dict[int, int]):
        self.ds = indexed_ds
        self.label_map = {int(k): int(v) for k, v in label_map.items()}

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i: int):
        x, y, idx = self.ds[i]
        if int(idx) in self.label_map:
            y = int(self.label_map[int(idx)])
        return x, y, idx


class CombinedPoisonedDataset(Dataset):
    """
    Combine pixel deltas and label flips in one dataset.
    If idx in deltas -> add delta; if idx in label_map -> override label.
    """
    def __init__(
        self,
        indexed_ds: IndexedDataset,
        target_idx_set: Set[int],
        deltas: Dict[int, torch.nn.Parameter],
        label_map: Dict[int, int],
        clamp=(0.0, 1.0),
    ):
        self.ds = indexed_ds
        self.tset = set(int(i) for i in target_idx_set)
        self.deltas = {int(k): v for k, v in deltas.items()}
        self.label_map = {int(k): int(v) for k, v in label_map.items()}
        self.clamp = clamp

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i: int):
        x, y, idx = self.ds[i]
        ii = int(idx)
        if ii in self.tset and ii in self.deltas:
            x = (x + self.deltas[ii]).clamp(*self.clamp)
        if ii in self.label_map:
            y = self.label_map[ii]
        return x, y, idx
