"""Multi-Query Associative Recall (Arora et al., 2024 — Zoology).

A sequence of (key, value) pairs is followed by query keys. The model must
output the value associated with each query. We expose this as a sequence
labelling task with a single output position per query.

Token vocabulary layout (all integers, fed via an embedding):
  0 .. K-1          : keys
  K .. K+V-1        : values
  K+V               : <pad>
  K+V+1             : <q>          (separator before queries)

For simplicity we evaluate accuracy only on the query positions (mask).
"""
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset


def generate_mqar(
    num_samples: int,
    seq_len: int,
    num_keys: int = 16,
    num_values: int = 16,
    num_pairs: int = 4,
    seed: int = 42,
):
    rng = np.random.RandomState(seed)
    PAD = num_keys + num_values
    QSEP = num_keys + num_values + 1
    vocab_size = num_keys + num_values + 2

    X = np.full((num_samples, seq_len), PAD, dtype=np.int64)
    Y = np.full((num_samples, seq_len), -100, dtype=np.int64)  # ignore_index
    for i in range(num_samples):
        keys = rng.choice(num_keys, size=num_pairs, replace=False)
        vals = rng.randint(0, num_values, size=num_pairs)
        kv_tokens = []
        for k, v in zip(keys, vals):
            kv_tokens.extend([int(k), num_keys + int(v)])

        # how many queries we can fit
        budget = seq_len - len(kv_tokens) - 1  # -1 for QSEP
        budget = max(0, budget)
        # need pairs of [query_key, slot_to_predict_value]; one pair = 2 tokens
        n_q = max(1, min(num_pairs, budget // 2))

        seq = list(kv_tokens) + [QSEP]
        for _ in range(n_q):
            j = rng.randint(num_pairs)
            qk = int(keys[j])
            ans = num_keys + int(vals[j])
            pos_query_key = len(seq)
            seq.append(qk)        # query key
            pos_answer = len(seq)
            seq.append(PAD)       # placeholder; model predicts value here
            X[i, :len(seq)] = seq
            Y[i, pos_answer] = ans

        if len(seq) <= seq_len:
            X[i, :len(seq)] = seq
        else:
            X[i] = np.array(seq[:seq_len], dtype=np.int64)

    return torch.from_numpy(X), torch.from_numpy(Y), vocab_size


@dataclass
class MQARMeta:
    vocab_size: int
    num_classes: int


class MQARDataset(Dataset):
    """Expose `(input_ids_long, target_seq)` and stash vocab_size on the object."""

    def __init__(
        self,
        num_samples: int,
        seq_len: int,
        num_keys: int = 16,
        num_values: int = 16,
        num_pairs: int = 4,
        seed: int = 42,
    ):
        X, Y, vocab_size = generate_mqar(
            num_samples, seq_len, num_keys, num_values, num_pairs, seed
        )
        self.X = X  # (N, L) long
        self.Y = Y  # (N, L) long, with -100 outside answer slots
        self.meta = MQARMeta(vocab_size=vocab_size, num_classes=num_keys + num_values + 2)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]
