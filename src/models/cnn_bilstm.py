import torch
from torch import nn


class CNNBiLSTM(nn.Module):
    """Model 3: conv feature extractor followed by a bidirectional LSTM that
    models dependencies between positions. Only worth keeping if it beats the
    plain CNN on validation data beyond seed-to-seed noise."""

    def __init__(self, seq_len: int = 23, extra_dim: int = 0, channels: int = 64,
                 kernel_size: int = 5, lstm_hidden: int = 64, hidden: int = 64,
                 dropout: float = 0.3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(4, channels, kernel_size, padding=kernel_size // 2),
            nn.BatchNorm1d(channels), nn.ReLU(),
        )
        self.lstm = nn.LSTM(channels, lstm_hidden, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(4 * lstm_hidden + extra_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor, extra: torch.Tensor | None = None) -> torch.Tensor:
        z = self.conv(x.transpose(1, 2)).transpose(1, 2)        # (B, L, C)
        out, _ = self.lstm(z)                                   # (B, L, 2H)
        z = torch.cat([out.mean(dim=1), out.max(dim=1).values], dim=1)
        if extra is not None and extra.shape[1] > 0:
            z = torch.cat([z, extra], dim=1)
        return self.head(z).squeeze(-1)
