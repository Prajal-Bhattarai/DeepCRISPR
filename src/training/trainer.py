import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn


@torch.no_grad()
def predict(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    """Return (y_true, y_pred) in the model's (possibly scaled) target space."""
    model.eval()
    ys, ps = [], []
    for x, extra, y in loader:
        p = model(x.to(device), extra.to(device))
        ys.append(y.numpy())
        ps.append(p.cpu().numpy())
    return np.concatenate(ys), np.concatenate(ps)


def _run_epoch(model, loader, device, criterion, optimizer=None, grad_clip=None) -> float:
    train = optimizer is not None
    model.train(train)
    total, n = 0.0, 0
    with torch.set_grad_enabled(train):
        for x, extra, y in loader:
            x, extra, y = x.to(device), extra.to(device), y.to(device)
            loss = criterion(model(x, extra), y)
            if train:
                optimizer.zero_grad()
                loss.backward()
                if grad_clip:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
            total += loss.item() * len(y)
            n += len(y)
    return total / max(n, 1)


def fit(model, train_loader, val_loader, tcfg: dict, device, run_name: str,
        checkpoint_dir="checkpoints", metrics_dir="results/metrics",
        extra_state: dict | None = None, verbose: bool = True) -> dict:
    """Train with AdamW, ReduceLROnPlateau and early stopping on validation loss.
    The best-validation checkpoint is saved and reloaded into `model`."""
    model.to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"],
                                  weight_decay=tcfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=tcfg["lr_factor"], patience=tcfg["lr_patience"])

    ckpt_dir, met_dir = Path(checkpoint_dir), Path(metrics_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    met_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{run_name}.pt"

    history = {"train_loss": [], "val_loss": [], "lr": []}
    best, best_epoch, bad = float("inf"), -1, 0
    t0 = time.time()
    for epoch in range(tcfg["epochs"]):
        tr = _run_epoch(model, train_loader, device, criterion, optimizer, tcfg.get("grad_clip"))
        va = _run_epoch(model, val_loader, device, criterion)
        scheduler.step(va)
        history["train_loss"].append(tr)
        history["val_loss"].append(va)
        history["lr"].append(optimizer.param_groups[0]["lr"])
        if verbose:
            print(f"[{run_name}] epoch {epoch + 1:3d} train {tr:.5f} val {va:.5f} "
                  f"lr {optimizer.param_groups[0]['lr']:.2e}")
        if va < best - 1e-6:
            best, best_epoch, bad = va, epoch, 0
            torch.save({"model_state": model.state_dict(), "epoch": epoch,
                        "val_loss": va, **(extra_state or {})}, ckpt_path)
        else:
            bad += 1
            if bad >= tcfg["patience"]:
                if verbose:
                    print(f"[{run_name}] early stopping at epoch {epoch + 1}")
                break

    model.load_state_dict(torch.load(ckpt_path, map_location=device)["model_state"])
    history.update(best_val_loss=best, best_epoch=best_epoch + 1,
                   train_seconds=time.time() - t0, checkpoint=str(ckpt_path))
    with open(met_dir / f"{run_name}_history.json", "w") as f:
        json.dump(history, f, indent=2)
    return history
