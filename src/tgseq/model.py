"""A small GRU. With a few hundred positives, small is the whole design."""
from __future__ import annotations

import torch
from torch import nn


class RiskGRU(nn.Module):
    def __init__(self, n_channels: int = 3, hidden: int = 32, layers: int = 1, dropout: float = 0.2):
        super().__init__()
        self.gru = nn.GRU(
            input_size=n_channels,
            hidden_size=hidden,
            num_layers=layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output, _ = self.gru(x)
        # Last step only: the label is about what happens next, so the summary
        # the model needs is the state it has arrived at.
        return self.head(output[:, -1, :]).squeeze(-1)


def positive_weight(labels: torch.Tensor) -> torch.Tensor:
    """pos_weight for BCEWithLogitsLoss at a fraction of a percent positives.

    Without it the model learns to answer "no" and stops there.
    """
    positives = labels.sum()
    negatives = len(labels) - positives
    if positives == 0:
        return torch.tensor(1.0)
    return (negatives / positives).clone().detach()
