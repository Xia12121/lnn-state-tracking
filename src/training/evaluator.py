"""Evaluation utilities — single dataset eval + length-generalisation sweep."""
from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


@torch.no_grad()
def evaluate_classifier(
    model: nn.Module,
    loader: DataLoader,
    device: str = "cuda",
    seq_label: bool = False,
    ignore_index: int = -100,
):
    model.eval()
    total_loss = 0.0
    correct, total = 0, 0
    n_samples = 0
    for X, Y in loader:
        X, Y = X.to(device), Y.to(device)
        logits = model(X)
        if seq_label:
            B, L, C = logits.shape
            loss = nn.functional.cross_entropy(
                logits.reshape(B * L, C), Y.reshape(B * L), ignore_index=ignore_index
            )
            preds = logits.argmax(dim=-1)
            mask = Y != ignore_index
            correct += (preds[mask] == Y[mask]).sum().item()
            total += mask.sum().item()
        else:
            loss = nn.functional.cross_entropy(logits, Y)
            preds = logits.argmax(dim=-1)
            correct += (preds == Y).sum().item()
            total += Y.numel()
        total_loss += loss.item() * X.size(0)
        n_samples += X.size(0)
    avg_loss = total_loss / max(n_samples, 1)
    acc = correct / max(total, 1)
    return avg_loss, acc


def length_generalisation_eval(
    model: nn.Module,
    dataset_factory,
    test_lengths: List[int],
    num_samples: int,
    seed: int,
    batch_size: int = 256,
    device: str = "cuda",
    seq_label: bool = False,
) -> Dict[int, float]:
    """Evaluate `model` on freshly-generated test data at each length."""
    out: Dict[int, float] = {}
    for L in test_lengths:
        ds = dataset_factory(num_samples, L, seed=seed)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
        _, acc = evaluate_classifier(model, loader, device=device, seq_label=seq_label)
        out[L] = acc
    return out
