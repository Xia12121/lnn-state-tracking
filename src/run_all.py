"""Entry point. Trains a chosen set of models on a chosen task across seeds,
optionally evaluates length generalisation and dumps Jacobian eigenvalue
spectra.

Examples
--------

    # Phase 1: parity, default model zoo, 3 seeds
    python -m src.run_all --task parity --seeds 42 123 456

    # Phase 3: length generalisation
    python -m src.run_all --task parity --train-lengths 20 40 \\
        --test-lengths 20 40 80 160 256 512

    # Phase 4: ablations + eigenvalue tracking
    python -m src.run_all --task parity \\
        --models CfC-mini CfC-fixed-tau CfC-linear CfC-input-dep-only \\
        --track-eigenvalues
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from src.data import TASKS
from src.data.parity import ParityDataset
from src.data.modular_counting import ModularCountingDataset
from src.data.dyck import Dyck1Dataset
from src.data.mqar import MQARDataset
from src.models.registry import MODEL_NAMES, build_model
from src.training import train_one_run, length_generalisation_eval
from src.training.trainer import TrainConfig
from src.analysis.visualize import (
    plot_length_generalisation,
    plot_eigenvalues,
    plot_task_comparison,
)


# -- default model line-ups per phase --
DEFAULT_MODELS_FULL = [
    "CfC", "LTC",
    "LSTM", "GRU",
    "Mamba", "Mamba-neg",
    "S4D", "S4D-real",
    "LinearRNN", "LinearRNN-neg",
]


def _make_dataset(task: str, num_samples: int, seq_len: int, seed: int):
    if task == "parity":
        return ParityDataset(num_samples, seq_len, seed=seed)
    if task == "mod3":
        return ModularCountingDataset(num_samples, seq_len, mod=3, seed=seed)
    if task == "mod5":
        return ModularCountingDataset(num_samples, seq_len, mod=5, seed=seed)
    if task == "dyck1":
        return Dyck1Dataset(num_samples, seq_len, seed=seed)
    if task == "mqar":
        return MQARDataset(num_samples, seq_len, seed=seed)
    raise KeyError(task)


def _factory_for_length_eval(task: str):
    if task == "parity":
        return lambda n, L, seed=0: ParityDataset(n, L, seed=seed)
    if task == "mod3":
        return lambda n, L, seed=0: ModularCountingDataset(n, L, mod=3, seed=seed)
    if task == "mod5":
        return lambda n, L, seed=0: ModularCountingDataset(n, L, mod=5, seed=seed)
    if task == "dyck1":
        return lambda n, L, seed=0: Dyck1Dataset(n, L, seed=seed)
    if task == "mqar":
        return lambda n, L, seed=0: MQARDataset(n, L, seed=seed)
    raise KeyError(task)


def _build_model_for_task(task: str, model_name: str, hidden_size: int, sample_dataset):
    meta = TASKS[task]
    if task == "mqar":
        vocab_size = sample_dataset.meta.vocab_size
        # Use embedding dim == hidden_size for simplicity.
        return build_model(
            model_name,
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_classes=vocab_size,
            vocab_size=vocab_size,
            seq_label=True,
        )
    return build_model(
        model_name,
        input_size=meta["input_size"],
        hidden_size=hidden_size,
        num_classes=meta["num_classes"],
        seq_label=meta.get("is_seq_label", False),
    )


def _track_eigenvalues_for_cfc(model, x_seq, hidden_size, device):
    """If model wraps a CfCLikeRNN, walk its cell and harvest the spectrum."""
    from src.models.cfc_ablations import CfCLikeRNN
    from src.analysis.eigenvalue_tracker import collect_jacobian_eigenvalues, cfc_like_step_fn

    if not isinstance(model.backbone, CfCLikeRNN):
        return None

    cell = model.backbone.cell
    cell.eval()
    h0 = torch.zeros(hidden_size, device=device)
    return collect_jacobian_eigenvalues(
        cfc_like_step_fn(cell), x_seq.to(device), h0
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=list(TASKS.keys()))
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS_FULL,
                    help="Subset of model names; default = full zoo")
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    ap.add_argument("--train-samples", type=int, default=20000)
    ap.add_argument("--val-samples", type=int, default=4000)
    ap.add_argument("--test-samples", type=int, default=4000)
    ap.add_argument("--train-lengths", nargs="+", type=int, default=[40])
    ap.add_argument("--test-lengths", nargs="+", type=int, default=None,
                    help="If given, run length-generalisation evaluation.")
    ap.add_argument("--track-eigenvalues", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--fig-dir", default="figures")
    ap.add_argument("--wandb-project", default=None,
                    help="If set, every (model, seed) run is logged as a separate wandb run.")
    ap.add_argument("--wandb-entity", default=None)
    ap.add_argument("--wandb-group", default=None,
                    help="Group name in wandb; defaults to the run-id.")
    args = ap.parse_args()

    device = args.device if torch.cuda.is_available() else "cpu"

    run_id = f"{args.task}_h{args.hidden}_{int(time.time())}"
    out_dir = Path(args.out_dir) / args.task
    fig_dir = Path(args.fig_dir) / args.task
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    wandb_module = None
    if args.wandb_project is not None:
        try:
            import wandb as wandb_module  # type: ignore
        except ImportError:
            print("[wandb] package not installed; running without W&B logging.")
            wandb_module = None
    wandb_group = args.wandb_group or run_id

    summary: Dict[str, Dict] = {
        "task": args.task,
        "hidden": args.hidden,
        "epochs": args.epochs,
        "seeds": args.seeds,
        "train_lengths": args.train_lengths,
        "test_lengths": args.test_lengths,
        "models": {},
    }

    # If length generalisation is requested, train on the longest training
    # length only (cleanest comparison); we re-use the same trained model for
    # all test lengths.
    train_len = max(args.train_lengths)
    val_len = train_len

    spectra: Dict[str, np.ndarray] = {}

    for model_name in args.models:
        if model_name not in MODEL_NAMES:
            print(f"[skip] unknown model {model_name}")
            continue

        per_seed = []
        len_gen_runs: List[Dict[int, float]] = []

        for seed in args.seeds:
            torch.manual_seed(seed)
            np.random.seed(seed)

            train_set = _make_dataset(args.task, args.train_samples, train_len, seed)
            val_set = _make_dataset(args.task, args.val_samples, val_len, seed + 1)

            model = _build_model_for_task(args.task, model_name, args.hidden, train_set)
            cfg = TrainConfig(
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                seq_label=TASKS[args.task].get("is_seq_label", False),
            )

            print(f"\n=== {model_name} | seed={seed} | params={sum(p.numel() for p in model.parameters()):,} ===")

            def _cb(epoch, m):
                if (epoch + 1) % max(1, args.epochs // 10) == 0 or epoch == args.epochs - 1:
                    print(
                        f"  ep{epoch:>3d}  trL={m['train_loss']:.4f} trA={m['train_acc']:.3f} "
                        f"vlL={m['val_loss']:.4f} vlA={m['val_acc']:.3f} best={m['best']:.3f}"
                    )

            wb_run = None
            if wandb_module is not None:
                wb_run = wandb_module.init(
                    project=args.wandb_project,
                    entity=args.wandb_entity,
                    group=wandb_group,
                    name=f"{model_name}__seed{seed}",
                    job_type=args.task,
                    config={
                        "task": args.task,
                        "model": model_name,
                        "seed": seed,
                        "hidden": args.hidden,
                        "epochs": args.epochs,
                        "batch_size": args.batch_size,
                        "lr": args.lr,
                        "train_samples": args.train_samples,
                        "val_samples": args.val_samples,
                        "train_seq_len": train_len,
                        "n_params": sum(p.numel() for p in model.parameters()),
                    },
                    reinit=True,
                )

            res = None
            try:
                res = train_one_run(
                    model, train_set, val_set, cfg,
                    device=device, progress_cb=_cb, wandb_run=wb_run,
                )
            finally:
                if wb_run is not None:
                    if res is not None:
                        wb_run.summary["best_val_acc"] = res.best_val_acc
                        wb_run.summary["best_epoch"] = res.best_epoch
                        wb_run.summary["wall_seconds"] = res.wall_seconds
                    wb_run.finish()
            if res is None:
                continue
            per_seed.append({
                "seed": seed,
                "best_val_acc": res.best_val_acc,
                "best_epoch": res.best_epoch,
                "wall_seconds": res.wall_seconds,
                "n_params": res.n_params,
                "train_acc_curve": res.train_acc,
                "val_acc_curve": res.val_acc,
            })

            if args.test_lengths is not None:
                len_gen = length_generalisation_eval(
                    model,
                    _factory_for_length_eval(args.task),
                    args.test_lengths,
                    args.test_samples,
                    seed=seed + 999,
                    batch_size=args.batch_size,
                    device=device,
                    seq_label=TASKS[args.task].get("is_seq_label", False),
                )
                len_gen_runs.append(len_gen)

            if args.track_eigenvalues and seed == args.seeds[0]:
                # Use the first val sequence of length=train_len for the spectrum.
                x_one, _ = next(iter(torch.utils.data.DataLoader(val_set, batch_size=1)))
                if x_one.dim() == 3:  # parity etc.
                    x_seq = x_one[0]
                    spec = _track_eigenvalues_for_cfc(model, x_seq, args.hidden, device)
                    if spec is not None:
                        spectra[model_name] = spec

        # Aggregate
        accs = np.array([s["best_val_acc"] for s in per_seed], dtype=float)
        summary["models"][model_name] = {
            "best_val_acc_mean": float(accs.mean()),
            "best_val_acc_std": float(accs.std(ddof=0)),
            "n_params": per_seed[0]["n_params"] if per_seed else 0,
            "wall_seconds_mean": float(np.mean([s["wall_seconds"] for s in per_seed])) if per_seed else 0,
            "per_seed": per_seed,
        }

        if len_gen_runs:
            mean_curve = {L: float(np.mean([r[L] for r in len_gen_runs])) for L in len_gen_runs[0]}
            std_curve = {L: float(np.std([r[L] for r in len_gen_runs], ddof=0)) for L in len_gen_runs[0]}
            summary["models"][model_name]["len_gen_mean"] = mean_curve
            summary["models"][model_name]["len_gen_std"] = std_curve

    # Dump JSON summary
    out_file = out_dir / f"{run_id}.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved summary -> {out_file}")

    # ---- Figures ----
    table = {m: {args.task: summary["models"][m]["best_val_acc_mean"]} for m in summary["models"]}
    plot_task_comparison(
        table, str(fig_dir / f"{run_id}_models.png"),
        title=f"{args.task} (val acc)",
    )

    if args.test_lengths is not None:
        len_results = {
            m: summary["models"][m]["len_gen_mean"]
            for m in summary["models"]
            if "len_gen_mean" in summary["models"][m]
        }
        plot_length_generalisation(
            len_results, str(fig_dir / f"{run_id}_lengen.png"),
            title=f"Length generalisation: {args.task}",
            train_max_length=train_len,
        )

    if spectra:
        plot_eigenvalues(spectra, str(fig_dir / f"{run_id}_spectrum.png"))

    print("\nDone.")


if __name__ == "__main__":
    main()
