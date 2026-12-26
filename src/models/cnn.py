import torch
from torch import nn


class CNN1D(nn.Module):
    """Model 2: parallel 1D convolutions with different kernel widths
    (motif detectors), position-preserving pooling, dense head."""

    def __init__(self, seq_len: int = 23, extra_dim: int = 0, channels: int = 64,
                 kernel_sizes=(3, 5, 7), hidden: int = 128, dropout: float = 0.3):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(4, channels, k, padding=k // 2),
                nn.BatchNorm1d(channels),
                nn.ReLU(),
            ) for k in kernel_sizes
        ])
        self.pool = nn.MaxPool1d(2)
        flat = channels * len(kernel_sizes) * (seq_len // 2)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(flat + extra_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor, extra: torch.Tensor | None = None) -> torch.Tensor:
        z = x.transpose(1, 2)                                   # (B, 4, L)
        z = torch.cat([b(z) for b in self.branches], dim=1)     # (B, C*nk, L)
        z = self.pool(z).flatten(1)
        if extra is not None and extra.shape[1] > 0:
            z = torch.cat([z, extra], dim=1)
        return self.head(z).squeeze(-1)
