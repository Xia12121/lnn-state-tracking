"""Generic training loop shared by all models / tasks."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from .evaluator import evaluate_classifier


@dataclass
class TrainConfig:
    epochs: int = 50
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    early_stop_patience: int = 30
    use_amp: bool = False
    log_every: int = 0  # 0 = once per epoch
    seq_label: bool = False  # MQAR-style: target shape (B, L)
    ignore_index: int = -100


@dataclass
class TrainResult:
    train_acc: List[float] = field(default_factory=list)
    train_loss: List[float] = field(default_factory=list)
    val_acc: List[float] = field(default_factory=list)
    val_loss: List[float] = field(default_factory=list)
    best_val_acc: float = 0.0
    best_epoch: int = 0
    wall_seconds: float = 0.0
    n_params: int = 0


def _seq_label_loss(logits: torch.Tensor, targets: torch.Tensor, ignore_index: int):
    # logits: (B, L, C); targets: (B, L) with ignore_index for non-answer positions
    B, L, C = logits.shape
    return nn.functional.cross_entropy(
        logits.reshape(B * L, C), targets.reshape(B * L), ignore_index=ignore_index
    )


def train_one_run(
    model: nn.Module,
    train_set: Dataset,
    val_set: Dataset,
    cfg: TrainConfig,
    device: str = "cuda",
    progress_cb: Optional[Callable[[int, Dict[str, float]], None]] = None,
    wandb_run=None,
) -> TrainResult:
    device = device if torch.cuda.is_available() else "cpu"
    model = model.to(device)

    train_loader = DataLoader(train_set, batch_size=cfg.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_set, batch_size=cfg.batch_size, shuffle=False)

    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)

    result = TrainResult()
    result.n_params = sum(p.numel() for p in model.parameters())
    patience = cfg.early_stop_patience
    bad_epochs = 0
    t0 = time.time()

    for epoch in range(cfg.epochs):
        model.train()
        running_loss, running_correct, running_total = 0.0, 0, 0
        for X, Y in train_loader:
            X, Y = X.to(device), Y.to(device)
            logits = model(X)

            if cfg.seq_label:
                loss = _seq_label_loss(logits, Y, cfg.ignore_index)
                preds = logits.argmax(dim=-1)
                mask = Y != cfg.ignore_index
                running_correct += (preds[mask] == Y[mask]).sum().item()
                running_total += mask.sum().item()
            else:
                loss = nn.functional.cross_entropy(logits, Y)
                preds = logits.argmax(dim=-1)
                running_correct += (preds == Y).sum().item()
                running_total += Y.numel()

            opt.zero_grad(set_to_none=True)
            loss.backward()
            if cfg.grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            running_loss += loss.item() * X.size(0)

        sched.step()
        train_loss = running_loss / max(len(train_set), 1)
        train_acc = running_correct / max(running_total, 1)

        val_loss, val_acc = evaluate_classifier(
            model, val_loader, device=device, seq_label=cfg.seq_label, ignore_index=cfg.ignore_index
        )

        result.train_loss.append(train_loss)
        result.train_acc.append(train_acc)
        result.val_loss.append(val_loss)
        result.val_acc.append(val_acc)

        improved = val_acc > result.best_val_acc + 1e-5
        if improved:
            result.best_val_acc = val_acc
            result.best_epoch = epoch
            bad_epochs = 0
        else:
            bad_epochs += 1

        if progress_cb is not None:
            progress_cb(epoch, {
                "train_loss": train_loss, "train_acc": train_acc,
                "val_loss": val_loss, "val_acc": val_acc,
                "best": result.best_val_acc,
            })

        if wandb_run is not None:
            wandb_run.log({
                "epoch": epoch,
                "train/loss": train_loss,
                "train/acc": train_acc,
                "val/loss": val_loss,
                "val/acc": val_acc,
                "val/best_acc": result.best_val_acc,
                "lr": opt.param_groups[0]["lr"],
            }, step=epoch)

        if math.isnan(train_loss):
            break
        if bad_epochs >= patience:
            break

    result.wall_seconds = time.time() - t0
    return result
