"""Adapters that turn a heterogeneous zoo of RNN/SSM modules into a single
`(B, L, input_size) -> (B, L, hidden_size)` interface, then add a classifier
head on the last (or all) timesteps.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


class _Backbone(nn.Module):
    """Wraps an arbitrary RNN-like module so its forward returns just the
    sequence tensor (B, L, H)."""

    def __init__(self, module: nn.Module, expects_tuple_output: bool = False):
        super().__init__()
        self.module = module
        self.expects_tuple_output = expects_tuple_output

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.module(x)
        if self.expects_tuple_output and isinstance(out, tuple):
            out = out[0]
        elif isinstance(out, tuple):
            out = out[0]
        return out


class SequenceClassifier(nn.Module):
    """Last-timestep classifier wrapper.

    Args:
      backbone: a module accepting (B, L, input_size) and returning either
        (B, L, hidden_size) or (sequence, state) — both work.
      hidden_size: dim of backbone output features.
      num_classes: classifier output dim.
      input_proj: optional linear projection applied before the backbone (for
        models whose internal d_model != raw input dim).
      embedding: optional `nn.Embedding` for tasks whose inputs are token ids
        (MQAR). Replaces input_proj.
      seq_label: if True, predict at every timestep instead of only the last.
    """

    def __init__(
        self,
        backbone: nn.Module,
        hidden_size: int,
        num_classes: int,
        input_proj: Optional[nn.Module] = None,
        embedding: Optional[nn.Embedding] = None,
        seq_label: bool = False,
    ):
        super().__init__()
        self.embedding = embedding
        self.input_proj = input_proj
        self.backbone = backbone
        self.head = nn.Linear(hidden_size, num_classes)
        self.seq_label = seq_label
        self.hidden_size = hidden_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.embedding is not None:
            # x is (B, L) of token ids
            x = self.embedding(x)
        if self.input_proj is not None:
            x = self.input_proj(x)

        out = self.backbone(x)
        if isinstance(out, tuple):
            out = out[0]

        if self.seq_label:
            return self.head(out)
        return self.head(out[:, -1])
