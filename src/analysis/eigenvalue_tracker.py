"""Track Jacobian eigenvalues of a recurrent state transition.

For a recurrent cell h_{t+1} = f(x_t, h_t), the local linearisation at
(x_t, h_t) is J_t = ∂f/∂h_t. We compute the spectrum of J_t at each step on a
small batch and return the values as a complex numpy array. This is the data
that produces Figure 2 of the plan: CfC's spectrum should leak onto the
negative real axis / off the real line, while a vanilla diagonal SSM stays in
the non-negative real interval [0, 1].
"""
from __future__ import annotations

from typing import Callable, List

import numpy as np
import torch
import torch.nn as nn


@torch.no_grad()
def _detach(t):
    return t.detach()


def collect_jacobian_eigenvalues(
    cell_step: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    x_seq: torch.Tensor,
    h0: torch.Tensor,
    timesteps: List[int] | None = None,
) -> np.ndarray:
    """Compute eigenvalues of ∂h_{t+1}/∂h_t along a single trajectory.

    Args:
      cell_step: function taking (x_t, h_t) -> h_{t+1}. Both inputs are
                 batch-1 tensors of shape (1, input_size) and (1, hidden_size).
      x_seq:     (L, input_size) input sequence.
      h0:        (hidden_size,) initial state.
      timesteps: which steps to sample (defaults to all).

    Returns:
      array of shape (T, hidden_size) of complex eigenvalues.
    """
    L, _ = x_seq.shape
    if timesteps is None:
        timesteps = list(range(L))

    h = h0.clone().unsqueeze(0)  # (1, H)
    eigs = []
    for t in range(L):
        x_t = x_seq[t : t + 1]
        if t in timesteps:
            jac = torch.autograd.functional.jacobian(
                lambda h_: cell_step(x_t, h_), h
            ).squeeze()
            # jac may be (H, H) or (H, 1, H) etc. — squeeze + reshape.
            if jac.ndim > 2:
                jac = jac.reshape(h.shape[-1], h.shape[-1])
            ev = torch.linalg.eigvals(jac).cpu().numpy()
            eigs.append(ev)
        h = cell_step(x_t, h).detach()
    return np.stack(eigs, axis=0)  # (T, H), complex


def cfc_like_step_fn(model_cell: nn.Module) -> Callable:
    """Adapter for our CfCLikeCell."""
    def step(x_t, h):
        return model_cell(x_t, h)
    return step
