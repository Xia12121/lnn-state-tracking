"""Minimal selective SSM (Mamba-style) in pure PyTorch.

Two flavours:
  * default:    state-transition factor in (0, 1) — replicates the regime that
                Grazzi et al. (2024) prove cannot solve parity / mod-counting.
  * allow_neg:  factor lerp'ed toward an unconstrained tanh-bounded value, so
                effective "eigenvalues" can become negative (the Mamba-3 fix).

Not optimised — uses an explicit recurrent loop, fine for short synthetic
sequences on a 4060.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SelectiveSSMBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        expand: int = 2,
        allow_neg: bool = False,
        dt_min: float = 0.001,
        dt_max: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = expand * d_model
        self.allow_neg = allow_neg

        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

        # Per-channel delta from a low-rank projection of x.
        self.dt_proj_in = nn.Linear(self.d_inner, max(d_model // 16, 1), bias=False)
        self.dt_proj_out = nn.Linear(max(d_model // 16, 1), self.d_inner, bias=True)
        # Bias init so that softplus(bias) lies in [dt_min, dt_max].
        with torch.no_grad():
            inv = lambda v: torch.log(torch.expm1(torch.tensor(v)))
            self.dt_proj_out.bias.uniform_(inv(dt_min).item(), inv(dt_max).item())

        # B, C are input-dependent.
        self.B_proj = nn.Linear(self.d_inner, d_state, bias=False)
        self.C_proj = nn.Linear(self.d_inner, d_state, bias=False)

        # A: HiPPO-style diagonal init, log-parameterised so A = -exp(A_log) < 0.
        A = torch.arange(1, d_state + 1, dtype=torch.float).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))

        self.D = nn.Parameter(torch.ones(self.d_inner))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, d_model)
        B, L, _ = x.shape
        N = self.d_state

        xz = self.in_proj(x)            # (B, L, 2*d_inner)
        u, z = xz.chunk(2, dim=-1)
        u = F.silu(u)                   # (B, L, d_inner)

        delta = F.softplus(self.dt_proj_out(self.dt_proj_in(u)))  # (B, L, d_inner)
        Bt = self.B_proj(u)             # (B, L, N)
        Ct = self.C_proj(u)             # (B, L, N)

        if self.allow_neg:
            # Discretise via lerp toward a tanh-bounded base in (-1, 1).
            base = torch.tanh(self.A_log) * 0.99             # (d_inner, N)
            base = base.unsqueeze(0).unsqueeze(0)            # (1, 1, d_inner, N)
            A_bar = 1.0 - delta.unsqueeze(-1) * (1.0 - base) # (B, L, d_inner, N)
        else:
            A = -torch.exp(self.A_log)                       # (d_inner, N), < 0
            A_bar = torch.exp(delta.unsqueeze(-1) * A.unsqueeze(0).unsqueeze(0))

        B_bar = delta.unsqueeze(-1) * Bt.unsqueeze(-2)       # (B, L, d_inner, N)

        h = torch.zeros(B, self.d_inner, N, device=x.device, dtype=x.dtype)
        ys = []
        for t in range(L):
            h = A_bar[:, t] * h + B_bar[:, t] * u[:, t].unsqueeze(-1)
            y_t = (h * Ct[:, t].unsqueeze(1)).sum(dim=-1)    # (B, d_inner)
            ys.append(y_t)
        y = torch.stack(ys, dim=1) + u * self.D
        y = y * F.silu(z)
        return self.out_proj(y)
