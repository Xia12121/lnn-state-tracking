"""Plotting utilities for the LNN state-tracking experiments.

All figures are saved into `figures/`; intermediate JSON dumps come from
`run_all.py`. Plots use matplotlib only (no seaborn theme dependencies) so
they render even in headless environments.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np


def _ensure_dir(p: str | Path) -> Path:
    out = Path(p)
    out.parent.mkdir(parents=True, exist_ok=True)
    return out


def plot_length_generalisation(
    results: Dict[str, Dict[int, float]],
    out_path: str,
    title: str = "Length generalisation",
    train_max_length: int | None = None,
):
    import matplotlib.pyplot as plt

    out = _ensure_dir(out_path)
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, lens_to_acc in results.items():
        lens = sorted(lens_to_acc.keys())
        accs = [lens_to_acc[L] for L in lens]
        ax.plot(lens, accs, marker="o", label=name)
    if train_max_length is not None:
        ax.axvline(train_max_length, color="grey", ls="--", alpha=0.6, label=f"train L={train_max_length}")
    ax.set_xlabel("Test sequence length")
    ax.set_ylabel("Accuracy")
    ax.set_title(title)
    ax.set_ylim(0.4, 1.02)
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def plot_eigenvalues(
    spectra: Dict[str, np.ndarray],
    out_path: str,
    title: str = "Jacobian eigenvalue spectrum",
):
    """spectra[name] is a complex array of eigenvalues (any shape, flattened)."""
    import matplotlib.pyplot as plt

    out = _ensure_dir(out_path)
    n = len(spectra)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4), squeeze=False)
    for ax, (name, ev) in zip(axes[0], spectra.items()):
        ev = np.asarray(ev).reshape(-1)
        ax.scatter(ev.real, ev.imag, s=6, alpha=0.5)
        # Reference unit circle.
        theta = np.linspace(0, 2 * np.pi, 200)
        ax.plot(np.cos(theta), np.sin(theta), color="grey", lw=0.7)
        ax.axhline(0, color="grey", lw=0.4)
        ax.axvline(0, color="grey", lw=0.4)
        ax.set_xlabel("Re")
        ax.set_ylabel("Im")
        ax.set_title(name)
        ax.set_aspect("equal")
        lim = max(1.1, float(np.abs(ev).max()) * 1.1)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def plot_ablation_bars(
    results: Dict[str, float],
    out_path: str,
    title: str = "Ablation",
    ylabel: str = "Accuracy",
):
    import matplotlib.pyplot as plt

    out = _ensure_dir(out_path)
    names = list(results.keys())
    vals = [results[n] for n in names]
    fig, ax = plt.subplots(figsize=(max(6, len(names) * 0.7), 4))
    ax.bar(names, vals)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.tick_params(axis="x", labelrotation=30)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def plot_task_comparison(
    table: Dict[str, Dict[str, float]],
    out_path: str,
    title: str = "Models × tasks",
):
    """table[model][task] = accuracy."""
    import matplotlib.pyplot as plt

    out = _ensure_dir(out_path)
    models = list(table.keys())
    tasks: List[str] = sorted({t for row in table.values() for t in row.keys()})
    M = np.array([[table[m].get(t, np.nan) for t in tasks] for m in models])
    fig, ax = plt.subplots(figsize=(1.0 + 0.6 * len(tasks), 0.45 * len(models) + 1.0))
    im = ax.imshow(M, vmin=0, vmax=1, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(tasks)), tasks, rotation=30, ha="right")
    ax.set_yticks(range(len(models)), models)
    for i in range(len(models)):
        for j in range(len(tasks)):
            v = M[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        color="white" if v < 0.6 else "black", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="Accuracy")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
