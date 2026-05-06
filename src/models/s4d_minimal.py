"""Minimal S4D (diagonal SSM) in pure PyTorch.

We follow the S4D-Lin parameterisation: A = -A_re + i * A_im, with A_re > 0
guaranteed via softplus, and A_im a free real parameter. Discretisation uses
zero-order hold; the recurrence is computed in a Python loop. This is fast
enough for the synthetic tasks here.

When `real_only=True` the imaginary part is fixed to 0, recovering a pure
non-negative-eigenvalue diagonal real SSM (a closer analogue of "S4D without
complex tricks").
"""
from __future__ import annotations

import torch
import torch.nn as nn


class S4DBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        dt_min: float = 1e-3,
        dt_max: float = 1e-1,
        real_only: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.real_only = real_only

        self.in_proj = nn.Linear(d_model, d_model)

        # log_dt parameterises step size as exp(log_dt) per channel.
        log_dt = torch.rand(d_model) * (torch.log(torch.tensor(dt_max)) - torch.log(torch.tensor(dt_min))) + torch.log(torch.tensor(dt_min))
        self.log_dt = nn.Parameter(log_dt)

        # A = -exp(A_re_log) [+ i * A_im], shape (d_model, d_state)
        self.A_re_log = nn.Parameter(torch.log(0.5 * torch.ones(d_model, d_state)))
        if real_only:
            self.register_buffer("A_im", torch.zeros(d_model, d_state))
        else:
            self.A_im = nn.Parameter(torch.arange(d_state, dtype=torch.float).repeat(d_model, 1) * torch.pi)

        # Complex C; we keep B fixed at 1 (a common simplification).
        C = torch.randn(d_model, d_state, 2) * 0.02
        self.C = nn.Parameter(C)

        self.D = nn.Parameter(torch.ones(d_model))
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, d_model)
        B, L, D = x.shape
        N = self.d_state
        u = self.in_proj(x)  # (B, L, D)

        dt = torch.exp(self.log_dt)              # (D,)
        A_re = -torch.exp(self.A_re_log)         # (D, N)
        A = torch.complex(A_re, self.A_im)       # (D, N)
        # Zero-order-hold discretisation: A_bar = exp(dt * A); B_bar = (A_bar - 1)/A.
        dtA = dt.unsqueeze(-1) * A               # (D, N)
        A_bar = torch.exp(dtA)                   # (D, N) complex
        B_bar = (A_bar - 1.0) / A                # (D, N) complex (B=1)

        Cc = torch.complex(self.C[..., 0], self.C[..., 1])  # (D, N)

        h = torch.zeros(B, D, N, dtype=torch.complex64, device=x.device)
        ys = []
        u_complex = u.to(torch.complex64)
        for t in range(L):
            h = A_bar.unsqueeze(0) * h + B_bar.unsqueeze(0) * u_complex[:, t].unsqueeze(-1)
            y_t = 2 * (h * Cc.unsqueeze(0)).real.sum(dim=-1)  # (B, D)
            ys.append(y_t)
        y = torch.stack(ys, dim=1) + u * self.D
        return self.out_proj(y)
