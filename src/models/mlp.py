import torch
from torch import nn


class MLP(nn.Module):
    """Model 1: fully connected network on the flattened one-hot sequence."""

    def __init__(self, seq_len: int = 23, extra_dim: int = 0,
                 hidden=(256, 128, 64), dropout: float = 0.3):
        super().__init__()
        layers, d = [], seq_len * 4 + extra_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, extra: torch.Tensor | None = None) -> torch.Tensor:
        z = x.flatten(1)
        if extra is not None and extra.shape[1] > 0:
            z = torch.cat([z, extra], dim=1)
        return self.net(z).squeeze(-1)
