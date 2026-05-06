"""Dyck-1 — predict at every step whether the prefix so far is a valid
Dyck-1 prefix (i.e. all running depths >= 0).

Inputs: '(' encoded as +1, ')' as -1. This is sampled uniformly per step,
so on average half the prefixes drop below zero somewhere in the sequence
— the labels are non-trivially mixed and the task requires tracking a
persistent "have I crashed" flag.
"""
import numpy as np
import torch
from torch.utils.data import Dataset


def generate_dyck1(
    num_samples: int,
    seq_len: int,
    seed: int = 42,
    per_step: bool = True,
):
    rng = np.random.RandomState(seed)
    raw = rng.choice([-1, 1], size=(num_samples, seq_len)).astype(np.int64)
    depths = np.cumsum(raw, axis=1)                                # (N, L)
    cum_min = np.minimum.accumulate(depths, axis=1)                # (N, L)
    valid_prefix = (cum_min >= 0).astype(np.int64)                 # (N, L), 0/1

    X = raw.astype(np.float32)[..., None]                          # (N, L, 1), +/-1
    if per_step:
        Y = valid_prefix
    else:
        Y = valid_prefix[:, -1]
    return torch.from_numpy(X), torch.from_numpy(Y)


class Dyck1Dataset(Dataset):
    def __init__(self, num_samples: int, seq_len: int, seed: int = 42, per_step: bool = True):
        self.per_step = per_step
        self.X, self.Y = generate_dyck1(num_samples, seq_len, seed, per_step=per_step)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]
