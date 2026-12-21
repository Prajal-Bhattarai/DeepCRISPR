"""Training loop (Adam + MSE, early stopping, best-checkpoint saving) and a run wrapper.

The test partition is never loaded here: model selection uses the validation set only.
"""
from __future__ import annotations

import copy
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn

from . import visualization as viz
from .dataset import make_dataloaders
from .evaluate import evaluate_predictions, predict_loader
from .model import build_model, count_parameters, save_checkpoint
from .preprocessing import TARGET_COLUMN
from .utils import MODEL_INFO, result_dirs, save_json, seed_everything

def run_epoch(model, loader, loss_fn, device, optimizer=None) -> float:
    """One pass over a loader. Trains if an optimizer is given, otherwise evaluates."""
    training = optimizer is not None
    model.train(training)
    total, count = 0.0, 0
    with torch.enable_grad() if training else torch.no_grad():
        for x, cell, y in loader:
            x, cell, y = x.to(device), cell.to(device), y.to(device)
            prediction = model(x, cell)
            if prediction.shape != y.shape:
                raise RuntimeError(f"Output shape {tuple(prediction.shape)} != target shape {tuple(y.shape)}")
            loss = loss_fn(prediction, y)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            total += loss.item() * y.size(0)
            count += y.size(0)
    return total / count


def fit(
    model: nn.Module,
    train_loader,
    val_loader,
    device,
    *,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    epochs: int = 100,
    patience: int = 15,
    min_delta: float = 0.0,
    checkpoint_path: str | Path | None = None,
    checkpoint_meta: dict | None = None,
    verbose: bool = True,
) -> dict:
    """Train with Adam/MSE; stop early when validation loss stops improving.

    The weights with the lowest validation loss are restored at the end (and saved to
    ``checkpoint_path`` when given). Returns the epoch history and summary.
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()
    best_loss, best_epoch, best_state = float("inf"), 0, None
    bad_epochs, stopped_early = 0, False
    history = []

    for epoch in range(1, epochs + 1):
        train_loss = run_epoch(model, train_loader, loss_fn, device, optimizer)
        val_loss = run_epoch(model, val_loader, loss_fn, device)
        current_lr = optimizer.param_groups[0]["lr"]

        if val_loss < best_loss - min_delta:
            best_loss, best_epoch, bad_epochs = val_loss, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
            if checkpoint_path is not None:
                meta = dict(checkpoint_meta or {})
                meta.update({"best_val_loss": float(best_loss), "best_epoch": epoch})
                save_checkpoint(checkpoint_path, model, meta)
            status = "improved -> checkpoint saved" if checkpoint_path is not None else "improved"
        else:
            bad_epochs += 1
            status = f"no improvement ({bad_epochs}/{patience})"
            if bad_epochs >= patience:
                stopped_early = True
                status = "EARLY STOP"

        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                        "lr": current_lr, "best_val_loss": best_loss})
        if verbose:
            print(f"epoch {epoch:03d}/{epochs} | train {train_loss:.5f} | val {val_loss:.5f} | "
                  f"lr {current_lr:.1e} | best {best_loss:.5f} (ep {best_epoch}) | {status}")
        if stopped_early:
            break

    model.load_state_dict(best_state)  # restore the best weights
    return {"history": history, "best_epoch": best_epoch, "best_val_loss": best_loss,
            "epochs_run": len(history), "stopped_early": stopped_early}


def resolve_hparams(cfg: dict, overrides: dict | None = None) -> dict:
    """Merge config defaults with (non-None) command-line overrides."""
    hparams = {"seed": cfg["seed"], **cfg["training"], **cfg["model"]}
    hparams.update({k: v for k, v in (overrides or {}).items() if v is not None})
    return hparams


def train_model(
    cfg: dict,
    model_type: str,
    splits: dict,
    cell_lines: list[str],
    device,
    *,
    name: str | None = None,
    overrides: dict | None = None,
    save_artifacts: bool = True,
    dirs: dict | None = None,
    verbose: bool = True,
) -> dict:
    """Train one model on the training split, select by validation, optionally save outputs."""
    hp = resolve_hparams(cfg, overrides)
    name = name or model_type
    dirs = dirs or result_dirs(cfg)
    seq_len = cfg["data"]["sequence_length"]

    seed_everything(hp["seed"])
    loaders = make_dataloaders(
        {"train": splits["train"], "val": splits["val"]},  # the test split is deliberately absent
        cell_lines, batch_size=hp["batch_size"], seed=hp["seed"],
        num_workers=hp["num_workers"], pin_memory=(device.type == "cuda"), sequence_length=seq_len,
    )
    kwargs = {"seq_len": seq_len, "dropout": hp["dropout"], "batch_norm": hp["batch_norm"]}
    if model_type == "cellline_cnn":
        kwargs["n_cell_lines"] = len(cell_lines)
    model = build_model(model_type, **kwargs).to(device)
    n_params = count_parameters(model)

    if verbose:
        dev_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
        print(f"\n=== Training {name} | {n_params:,} parameters | device: {dev_name} ===")

    display = MODEL_INFO.get(model_type, (model_type, ""))[0]
    meta = {"name": name, "display_name": display, "sequence_length": seq_len,
            "cell_lines": list(cell_lines), "hyperparameters": hp, "n_parameters": n_params}
    ckpt_path = dirs["models"] / f"{name}.pth" if save_artifacts else None

    start = time.perf_counter()
    outcome = fit(
        model, loaders["train"], loaders["val"], device,
        lr=hp["learning_rate"], weight_decay=hp["weight_decay"], epochs=hp["epochs"],
        patience=hp["patience"], min_delta=hp["min_delta"],
        checkpoint_path=ckpt_path, checkpoint_meta=meta, verbose=verbose,
    )
    outcome["train_seconds"] = time.perf_counter() - start
    outcome["n_parameters"] = n_params
    outcome["name"] = name

    if save_artifacts:
        history = pd.DataFrame(outcome["history"])
        history.to_csv(dirs["experiments"] / f"{name}_history.csv", index=False)
        viz.plot_loss_curves(history, dirs["plots"] / f"{name}_loss_curves.png", f"{display}: training vs validation loss")
        y_true, y_pred, _ = predict_loader(model, loaders["val"], device)
        val_ds = loaders["val"].dataset
        outcome["val_metrics"] = evaluate_predictions(
            name, "val", val_ds.sequences, val_ds.cell_line_names, y_true, y_pred, dirs)
        save_json({**meta, "device": str(device), "best_epoch": outcome["best_epoch"],
                   "best_val_loss": outcome["best_val_loss"], "epochs_run": outcome["epochs_run"],
                   "stopped_early": outcome["stopped_early"],
                   "train_seconds": outcome["train_seconds"]},
                  dirs["experiments"] / f"{name}_training_config.json")
    return outcome
