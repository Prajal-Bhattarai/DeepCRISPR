"""1D-CNN regression models and checkpoint helpers.

* ``SequenceCNN``  - uses only the one-hot sgRNA sequence.
* ``CellLineCNN``  - same convolutional trunk, plus a one-hot cell-line vector that is
  concatenated with the CNN features before the fully connected layers.

Baseline shapes (sequence length 23):
    [B, 23, 4] -> permute -> [B, 4, 23] -> Conv(4->32, k=3) -> [B, 32, 21] -> pool -> [B, 32, 10]
    -> Conv(32->64, k=3) -> [B, 64, 8] -> pool -> [B, 64, 4] -> flatten -> [B, 256]
    -> Linear(256->64) -> ReLU -> Linear(64->1) -> [B]
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .utils import to_jsonable

HIDDEN_UNITS = 64


def conv_output_length(seq_len: int) -> int:
    """Length of the feature map after conv(k=3) -> pool(2) -> conv(k=3) -> pool(2)."""
    length = (seq_len - 2) // 2
    length = (length - 2) // 2
    return length


class _ConvTrunk(nn.Module):
    """Two Conv1d blocks that turn [B, L, 4] one-hot input into a flat feature vector."""

    def __init__(self, seq_len: int, batch_norm: bool = False):
        super().__init__()
        if conv_output_length(seq_len) < 1:
            raise ValueError(f"sequence length {seq_len} is too short for this architecture")
        self.seq_len = seq_len
        layers: list[nn.Module] = [nn.Conv1d(in_channels=4, out_channels=32, kernel_size=3)]
        if batch_norm:
            layers.append(nn.BatchNorm1d(32))
        layers += [nn.ReLU(), nn.MaxPool1d(kernel_size=2)]
        layers.append(nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3))
        if batch_norm:
            layers.append(nn.BatchNorm1d(64))
        layers += [nn.ReLU(), nn.MaxPool1d(kernel_size=2)]
        self.features = nn.Sequential(*layers)
        self.out_dim = 64 * conv_output_length(seq_len)  # 64 * 4 = 256 for length 23

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 3 or x.shape[1] != self.seq_len or x.shape[2] != 4:
            raise ValueError(
                f"Expected input of shape [batch, {self.seq_len}, 4], got {tuple(x.shape)}"
            )
        x = x.permute(0, 2, 1)  # [B, L, 4] -> [B, 4, L] for Conv1d
        return self.features(x).flatten(start_dim=1)


class SequenceCNN(nn.Module):
    """Sequence-only CNN. ``cell_idx`` is accepted (and ignored) for a uniform interface."""

    model_type = "sequence_cnn"

    def __init__(self, seq_len: int = 23, dropout: float = 0.0, batch_norm: bool = False):
        super().__init__()
        self.init_kwargs = {"seq_len": seq_len, "dropout": dropout, "batch_norm": batch_norm}
        self.trunk = _ConvTrunk(seq_len, batch_norm)
        self.head = nn.Sequential(
            nn.Linear(self.trunk.out_dim, HIDDEN_UNITS),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(HIDDEN_UNITS, 1),
        )

    def forward(self, x: torch.Tensor, cell_idx: torch.Tensor | None = None) -> torch.Tensor:
        return self.head(self.trunk(x)).squeeze(-1)  # [B]


class CellLineCNN(nn.Module):
    """CNN sequence features concatenated with a one-hot cell-line vector."""

    model_type = "cellline_cnn"

    def __init__(self, seq_len: int = 23, n_cell_lines: int = 4, dropout: float = 0.0, batch_norm: bool = False):
        super().__init__()
        self.init_kwargs = {
            "seq_len": seq_len,
            "n_cell_lines": n_cell_lines,
            "dropout": dropout,
            "batch_norm": batch_norm,
        }
        self.n_cell_lines = n_cell_lines
        self.trunk = _ConvTrunk(seq_len, batch_norm)
        self.head = nn.Sequential(
            nn.Linear(self.trunk.out_dim + n_cell_lines, HIDDEN_UNITS),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(HIDDEN_UNITS, 1),
        )

    def forward(self, x: torch.Tensor, cell_idx: torch.Tensor | None = None) -> torch.Tensor:
        if cell_idx is None:
            raise ValueError("CellLineCNN requires cell_idx (integer cell-line indices).")
        if cell_idx.dim() != 1 or cell_idx.shape[0] != x.shape[0]:
            raise ValueError(f"cell_idx must have shape [{x.shape[0]}], got {tuple(cell_idx.shape)}")
        features = self.trunk(x)
        cell_onehot = F.one_hot(cell_idx.long(), num_classes=self.n_cell_lines).to(features.dtype)
        return self.head(torch.cat([features, cell_onehot], dim=1)).squeeze(-1)  # [B]


MODEL_REGISTRY = {"sequence_cnn": SequenceCNN, "cellline_cnn": CellLineCNN}


def build_model(model_type: str, **kwargs) -> nn.Module:
    """Instantiate a model by name ('sequence_cnn' or 'cellline_cnn')."""
    if model_type not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{model_type}'. Choose from {list(MODEL_REGISTRY)}.")
    return MODEL_REGISTRY[model_type](**kwargs)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_checkpoint(path: str | Path, model: nn.Module, meta: dict) -> None:
    """Save weights plus everything needed to rebuild the model and reproduce inference."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_type": model.model_type,
            "model_kwargs": to_jsonable(model.init_kwargs),
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "meta": to_jsonable(meta),
        },
        path,
    )


def load_checkpoint(path: str | Path, device: torch.device | str = "cpu") -> tuple[nn.Module, dict]:
    """Rebuild the model from a checkpoint (weights_only load) and return (model, checkpoint)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = build_model(checkpoint["model_type"], **checkpoint["model_kwargs"])
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    return model, checkpoint
