"""PyTorch Dataset and DataLoader factory for sgRNA efficacy regression."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from .preprocessing import (
    CELL_LINE_COLUMN,
    SEQUENCE_COLUMN,
    SEQUENCE_LENGTH,
    TARGET_COLUMN,
    encode_cell_lines,
    encode_sequences,
)


class CRISPRDataset(Dataset):
    """Holds pre-encoded tensors (encoding once is much faster than per-item encoding).

    Each item is ``(sequence [23, 4] float32, cell_line_index [] int64, efficacy [] float32)``.
    The sequence-only model simply ignores the cell-line index.
    """

    def __init__(self, dataframe: pd.DataFrame, cell_lines: list[str], sequence_length: int = SEQUENCE_LENGTH):
        for column in (SEQUENCE_COLUMN, TARGET_COLUMN, CELL_LINE_COLUMN):
            if column not in dataframe.columns:
                raise ValueError(f"DataFrame is missing required column '{column}'.")
        df = dataframe.reset_index(drop=True)
        self.sequences: list[str] = df[SEQUENCE_COLUMN].tolist()
        self.cell_line_names: list[str] = df[CELL_LINE_COLUMN].tolist()
        self.x = torch.from_numpy(encode_sequences(self.sequences, sequence_length))
        self.cell = torch.from_numpy(encode_cell_lines(self.cell_line_names, cell_lines))
        target = df[TARGET_COLUMN].to_numpy(dtype=np.float32)
        if not np.isfinite(target).all():
            raise ValueError("Target contains NaN or infinite values.")
        self.y = torch.from_numpy(target)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, index: int):
        return self.x[index], self.cell[index], self.y[index]


def make_dataloaders(
    splits: dict[str, pd.DataFrame],
    cell_lines: list[str],
    batch_size: int = 32,
    seed: int = 42,
    num_workers: int = 0,
    pin_memory: bool = False,
    sequence_length: int = SEQUENCE_LENGTH,
) -> dict[str, DataLoader]:
    """Create train/val/test loaders. Only the training loader is shuffled (seeded)."""
    generator = torch.Generator()
    generator.manual_seed(seed)
    loaders = {}
    for name, frame in splits.items():
        dataset = CRISPRDataset(frame, cell_lines, sequence_length)
        loaders[name] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(name == "train"),
            generator=generator if name == "train" else None,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
    return loaders
