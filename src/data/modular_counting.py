"""Modular counting — predict (running sum of inputs) mod m at every position."""
import numpy as np
import torch
from torch.utils.data import Dataset


def generate_modular_counting(
    num_samples: int,
    seq_len: int,
    mod: int = 3,
    seed: int = 42,
    per_step: bool = True,
):
    rng = np.random.RandomState(seed)
    raw = rng.randint(0, mod, size=(num_samples, seq_len)).astype(np.int64)
    cum = np.cumsum(raw, axis=1) % mod
    # Centre + scale inputs to roughly [-1, 1] for stable optimisation.
    centre = (mod - 1) / 2.0
    X = ((raw.astype(np.float32) - centre) / max(centre, 1.0))[..., None]
    if per_step:
        Y = cum.astype(np.int64)
    else:
        Y = cum[:, -1].astype(np.int64)
    return torch.from_numpy(X), torch.from_numpy(Y)


class ModularCountingDataset(Dataset):
    def __init__(self, num_samples: int, seq_len: int, mod: int = 3, seed: int = 42, per_step: bool = True):
        self.mod = mod
        self.per_step = per_step
        self.X, self.Y = generate_modular_counting(num_samples, seq_len, mod, seed, per_step=per_step)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]
