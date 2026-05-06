"""Parity task — predict cumulative parity at every position.

Last-timestep parity (the textbook formulation) is famously hard to learn from
random init: the optimiser collapses to "ignore the input, output 0.5/0.5"
which already achieves cross-entropy ln(2). Per-step supervision avoids this
trivial fixed point because gradients flow at every position.

The state-tracking property — does the model maintain a persistent running
state? — is preserved (in fact made stronger): the model must produce the
correct parity at every prefix, not just the final one.

Inputs are encoded as +/-1 (not 0/1): this keeps gradient magnitudes
balanced and removes the "all-zero prefix is a fixed point" pathology.
"""
import numpy as np
import torch
from torch.utils.data import Dataset


def generate_parity(
    num_samples: int,
    seq_len: int,
    seed: int = 42,
    per_step: bool = True,
):
    rng = np.random.RandomState(seed)
    bits = rng.randint(0, 2, size=(num_samples, seq_len)).astype(np.int64)  # 0/1
    cum = np.cumsum(bits, axis=1) % 2                                       # (N, L), 0/1
    X = (bits.astype(np.float32) * 2 - 1)[..., None]                        # +/-1, (N, L, 1)
    if per_step:
        Y = cum.astype(np.int64)                                            # (N, L)
    else:
        Y = cum[:, -1].astype(np.int64)                                     # (N,)
    return torch.from_numpy(X), torch.from_numpy(Y)


class ParityDataset(Dataset):
    def __init__(self, num_samples: int, seq_len: int, seed: int = 42, per_step: bool = True):
        self.X, self.Y = generate_parity(num_samples, seq_len, seed, per_step=per_step)
        self.seq_len = seq_len
        self.per_step = per_step

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]
