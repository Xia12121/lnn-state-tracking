"""CfC-style ablations.

We re-implement a small CfC-like cell so we can disable individual components
cleanly. The reference CfC update (closed-form approximation of LTC) is:

    f_t = sigmoid(W_f [x_t, h_{t-1}] + b_f)        # gate
    g_t = tanh   (W_g [x_t, h_{t-1}] + b_g)        # candidate
    tau_t = softplus(W_tau [x_t, h_{t-1}] + b_tau) # input-dependent rate
    decay_t = sigmoid(-tau_t)
    h_t = decay_t * h_{t-1} + (1 - decay_t) * (f_t * g_t)

Ablations:
  * fixed_tau:       use a learned but input-INDEPENDENT tau.
  * linear:          drop the f * g sigmoid/tanh non-linearity (pure linear
                     decay + linear candidate). Useful as a "what is the
                     non-linearity worth?" control.
  * input_dep_only:  keep tau input-dependent, but candidate path is linear in
                     [x, h]. Tests whether input-dependent gating alone is
                     enough.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CfCLikeCell(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        mode: str = "full",
    ):
        super().__init__()
        assert mode in {"full", "fixed_tau", "linear", "input_dep_only"}, mode
        self.mode = mode
        self.hidden_size = hidden_size

        in_dim = input_size + hidden_size
        self.W_g = nn.Linear(in_dim, hidden_size)
        if mode != "linear":
            self.W_f = nn.Linear(in_dim, hidden_size)
        if mode == "fixed_tau":
            self.tau = nn.Parameter(torch.zeros(hidden_size))
        else:
            self.W_tau = nn.Linear(in_dim, hidden_size)

    def forward(self, x_t: torch.Tensor, h_prev: torch.Tensor) -> torch.Tensor:
        z = torch.cat([x_t, h_prev], dim=-1)

        if self.mode == "linear":
            cand = self.W_g(z)                       # linear candidate
        else:
            g = torch.tanh(self.W_g(z))
            if self.mode in {"input_dep_only"}:
                # No multiplicative gating, but tau still input dependent.
                cand = g
            else:
                f = torch.sigmoid(self.W_f(z))
                cand = f * g

        if self.mode == "fixed_tau":
            tau = F.softplus(self.tau)               # (H,)
            decay = torch.sigmoid(-tau).unsqueeze(0).expand_as(h_prev)
        else:
            tau = F.softplus(self.W_tau(z))
            decay = torch.sigmoid(-tau)

        return decay * h_prev + (1.0 - decay) * cand


class CfCLikeRNN(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        mode: str = "full",
    ):
        super().__init__()
        self.cell = CfCLikeCell(input_size, hidden_size, mode=mode)
        self.hidden_size = hidden_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, input_size) → (B, L, hidden_size)
        B, L, _ = x.shape
        h = torch.zeros(B, self.hidden_size, device=x.device, dtype=x.dtype)
        outs = []
        for t in range(L):
            h = self.cell(x[:, t], h)
            outs.append(h)
        return torch.stack(outs, dim=1)
