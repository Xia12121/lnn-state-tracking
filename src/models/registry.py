"""Model factory.

Single entry point: `build_model(name, input_size, hidden_size, num_classes)`
returns a `SequenceClassifier`. Each backbone is normalised to expose a
`(B, L, input_size) -> (B, L, hidden_size)` forward pass.
"""
from __future__ import annotations

from typing import Optional

import torch.nn as nn

from .cfc_ablations import CfCLikeRNN
from .diagonal_lrnn import DiagonalLinearRNN
from .mamba_minimal import SelectiveSSMBlock
from .s4d_minimal import S4DBlock
from .wrappers import SequenceClassifier


# ---- backbone adapters ----

class _CfCAdapter(nn.Module):
    def __init__(self, input_size, units, ncps_class):
        super().__init__()
        self.rnn = ncps_class(input_size=input_size, units=units, batch_first=True)
        self.hidden_size = units

    def forward(self, x):
        out, _ = self.rnn(x)
        return out


class _RNNCellAdapter(nn.Module):
    """Adapter for nn.LSTM / nn.GRU that strips state from the output tuple."""

    def __init__(self, rnn):
        super().__init__()
        self.rnn = rnn

    def forward(self, x):
        out, _ = self.rnn(x)
        return out


# ---- factories ----

def _ncps_module(name: str):
    from ncps.torch import CfC, LTC  # imported lazily so import errors are local
    if name == "CfC":
        return CfC
    if name == "LTC":
        return LTC
    raise KeyError(name)


def _build_cfc_ncps(input_size, hidden_size, num_classes, kind: str):
    rnn_cls = _ncps_module(kind)
    backbone = _CfCAdapter(input_size, hidden_size, rnn_cls)
    return SequenceClassifier(backbone, hidden_size, num_classes)


def _build_lstm(input_size, hidden_size, num_classes):
    rnn = nn.LSTM(input_size, hidden_size, batch_first=True)
    return SequenceClassifier(_RNNCellAdapter(rnn), hidden_size, num_classes)


def _build_gru(input_size, hidden_size, num_classes):
    rnn = nn.GRU(input_size, hidden_size, batch_first=True)
    return SequenceClassifier(_RNNCellAdapter(rnn), hidden_size, num_classes)


def _build_mamba(input_size, hidden_size, num_classes, *, allow_neg=False):
    proj = nn.Linear(input_size, hidden_size)
    backbone = SelectiveSSMBlock(d_model=hidden_size, d_state=16, allow_neg=allow_neg)
    return SequenceClassifier(backbone, hidden_size, num_classes, input_proj=proj)


def _build_s4d(input_size, hidden_size, num_classes, *, real_only=False):
    proj = nn.Linear(input_size, hidden_size)
    backbone = S4DBlock(d_model=hidden_size, d_state=16, real_only=real_only)
    return SequenceClassifier(backbone, hidden_size, num_classes, input_proj=proj)


def _build_diag_lrnn(input_size, hidden_size, num_classes, *, allow_neg=False):
    backbone = DiagonalLinearRNN(d_model=hidden_size, d_state=hidden_size, allow_neg=allow_neg)
    proj = nn.Linear(input_size, hidden_size)
    return SequenceClassifier(backbone, hidden_size, num_classes, input_proj=proj)


def _build_cfc_ablation(input_size, hidden_size, num_classes, mode):
    backbone = CfCLikeRNN(input_size, hidden_size, mode=mode)
    return SequenceClassifier(backbone, hidden_size, num_classes)


_FACTORIES = {
    "CfC":              lambda i, h, c: _build_cfc_ncps(i, h, c, "CfC"),
    "LTC":              lambda i, h, c: _build_cfc_ncps(i, h, c, "LTC"),
    "LSTM":             _build_lstm,
    "GRU":              _build_gru,
    "Mamba":            lambda i, h, c: _build_mamba(i, h, c, allow_neg=False),
    "Mamba-neg":        lambda i, h, c: _build_mamba(i, h, c, allow_neg=True),
    "S4D":              lambda i, h, c: _build_s4d(i, h, c, real_only=False),
    "S4D-real":         lambda i, h, c: _build_s4d(i, h, c, real_only=True),
    "LinearRNN":        lambda i, h, c: _build_diag_lrnn(i, h, c, allow_neg=False),
    "LinearRNN-neg":    lambda i, h, c: _build_diag_lrnn(i, h, c, allow_neg=True),
    # CfC ablations (use our re-implementation, not ncps).
    "CfC-mini":         lambda i, h, c: _build_cfc_ablation(i, h, c, "full"),
    "CfC-fixed-tau":    lambda i, h, c: _build_cfc_ablation(i, h, c, "fixed_tau"),
    "CfC-linear":       lambda i, h, c: _build_cfc_ablation(i, h, c, "linear"),
    "CfC-input-dep-only": lambda i, h, c: _build_cfc_ablation(i, h, c, "input_dep_only"),
}

MODEL_NAMES = list(_FACTORIES.keys())


def build_model(
    name: str,
    input_size: int,
    hidden_size: int,
    num_classes: int,
    vocab_size: Optional[int] = None,
    seq_label: bool = False,
):
    """Build a SequenceClassifier wrapper around the named backbone.

    For token-level tasks (MQAR), pass `vocab_size` and `seq_label=True`; the
    factory then prepends an `nn.Embedding(vocab_size, input_size)`.
    """
    if name not in _FACTORIES:
        raise KeyError(f"Unknown model: {name}. Choices: {MODEL_NAMES}")
    model = _FACTORIES[name](input_size, hidden_size, num_classes)

    if vocab_size is not None:
        model.embedding = nn.Embedding(vocab_size, input_size)
    if seq_label:
        model.seq_label = True
    return model
