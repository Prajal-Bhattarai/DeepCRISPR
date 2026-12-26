import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from src.data.encoding import encode_batch
from src.data.preprocessing import TargetScaler


def cell_line_matrix(df: pd.DataFrame, cell_lines: list[str]) -> np.ndarray:
    """One-hot cell-line features, shape (N, len(cell_lines))."""
    idx = {c: i for i, c in enumerate(cell_lines)}
    out = np.zeros((len(df), len(cell_lines)), dtype=np.float32)
    for r, c in enumerate(df["cell_line"].astype(str)):
        out[r, idx[c]] = 1.0
    return out


class CRISPRDataset(Dataset):
    """Yields (x[L,4], extra[E], y). `extra` has E=0 when cell line is unused."""

    def __init__(self, df: pd.DataFrame, cell_lines: list[str] | None = None,
                 scaler: TargetScaler | None = None, use_cell_line: bool = False):
        self.x = torch.from_numpy(encode_batch(df["sequence"].tolist()))
        if use_cell_line:
            if not cell_lines:
                raise ValueError("cell_lines required when use_cell_line=True")
            self.extra = torch.from_numpy(cell_line_matrix(df, cell_lines))
        else:
            self.extra = torch.zeros((len(df), 0), dtype=torch.float32)
        y = df["label"].to_numpy(dtype=np.float64)
        if scaler is not None:
            y = scaler.transform(y)
        self.y = torch.from_numpy(y.astype(np.float32))

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.extra[i], self.y[i]


def make_loaders(splits: dict, meta: dict, batch_size: int, use_cell_line: bool,
                 scaler: TargetScaler, num_workers: int = 0, seed: int = 42):
    cell_lines = meta["cell_lines"]
    g = torch.Generator().manual_seed(seed)
    loaders = {}
    for name, df in splits.items():
        ds = CRISPRDataset(df, cell_lines, scaler, use_cell_line)
        loaders[name] = DataLoader(ds, batch_size=batch_size, shuffle=(name == "train"),
                                   num_workers=num_workers, generator=g if name == "train" else None)
    extra_dim = len(cell_lines) if use_cell_line else 0
    return loaders, extra_dim
