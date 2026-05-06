"""Diagonal linear RNN baseline.

  h_t = a * h_{t-1} + B * x_t
  y_t = C * h_t

where `a` is a per-channel scalar in either [0, 1] (default) or [-1, 1]
(`allow_neg=True`). This is the cleanest control for the Grazzi et al. result:
no non-linearity, no input-dependent gating, only the eigenvalue range
changes between conditions.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class DiagonalLinearRNN(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_state: int = 64,
        allow_neg: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.allow_neg = allow_neg

        self.in_proj = nn.Linear(d_model, d_state)
        self.out_proj = nn.Linear(d_state, d_model)

        # `raw` parameterises the eigenvalues; sigmoid → [0,1], tanh → [-1,1].
        self.raw = nn.Parameter(torch.zeros(d_state))
        if allow_neg:
            nn.init.uniform_(self.raw, -1.0, 1.0)
        else:
            nn.init.uniform_(self.raw, -2.0, 2.0)  # sigmoid'd into (~0.1, ~0.9)

    def eigenvalues(self) -> torch.Tensor:
        if self.allow_neg:
            return torch.tanh(self.raw) * 0.999
        return torch.sigmoid(self.raw)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, d_model)
        B, L, _ = x.shape
        u = self.in_proj(x)               # (B, L, d_state)
        a = self.eigenvalues()            # (d_state,)

        h = torch.zeros(B, self.d_state, device=x.device, dtype=x.dtype)
        ys = []
        for t in range(L):
            h = a * h + u[:, t]
            ys.append(h)
        y = torch.stack(ys, dim=1)        # (B, L, d_state)
        return self.out_proj(y)           # (B, L, d_model)
