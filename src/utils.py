"""Shared helpers: configuration, paths, seeding, device selection, JSON I/O."""
from __future__ import annotations

import json
import math
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# name -> (display name, input features) used in tables and plots
MODEL_INFO = {
    "mean_baseline": ("Mean prediction", "None (training-set mean)"),
    "cell_line_mean_baseline": ("Cell-line mean", "Cell line only"),
    "kmer_ridge": ("Ridge on k-mers", "k-mer (k=1-3) frequencies of sgRNA"),
    "kmer_cellline_ridge": ("Ridge on k-mers + cell line", "k-mer frequencies + cell-line one-hot"),
    "sequence_cnn": ("1D CNN (sequence-only)", "One-hot sgRNA (23x4)"),
    "cellline_cnn": ("1D CNN (cell-line-aware)", "One-hot sgRNA (23x4) + cell-line one-hot"),
}


def resolve_path(path: str | Path) -> Path:
    """Resolve a path relative to the project root (absolute paths are kept)."""
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_config(path: str | Path = "configs/config.yaml") -> dict:
    """Load the YAML configuration file."""
    with open(resolve_path(path), "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def result_dirs(cfg: dict) -> dict[str, Path]:
    """Return (and create) the output directories used by the pipeline."""
    results = resolve_path(cfg["paths"]["results"])
    dirs = {
        "metrics": results / "metrics",
        "plots": results / "plots",
        "experiments": results / "experiment_results",
        "models": resolve_path(cfg["paths"]["models"]),
        "processed": resolve_path(cfg["paths"]["processed"]),
    }
    for directory in dirs.values():
        directory.mkdir(parents=True, exist_ok=True)
    return dirs


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and (if installed) PyTorch for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
    except ImportError:  # non-torch code paths (baselines) still work
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(preference: str = "auto"):
    """Select a torch device: 'auto' uses CUDA when available, else CPU."""
    import torch

    preference = preference.lower()
    if preference not in {"auto", "cpu", "cuda"}:
        raise ValueError("device must be one of: auto, cpu, cuda")
    if preference == "cpu":
        return torch.device("cpu")
    if preference == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def to_jsonable(obj: Any) -> Any:
    """Convert NumPy/pandas/Path objects to plain JSON types (NaN/inf -> None)."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        value = float(obj)
        return None if (math.isnan(value) or math.isinf(value)) else value
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def save_json(obj: Any, path: str | Path) -> None:
    """Write an object as indented, valid JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(to_jsonable(obj), handle, indent=2)
        handle.write("\n")


def load_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)
