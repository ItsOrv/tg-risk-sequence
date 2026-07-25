"""Training loop with account-disjoint splits and early stopping on validation AP."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn
from torch.utils.data import DataLoader

from .data import SequenceDataset
from .model import RiskGRU, positive_weight


@dataclass
class TrainConfig:
    epochs: int = 40
    batch_size: int = 128
    learning_rate: float = 1e-3
    hidden: int = 32
    patience: int = 6
    seed: int = 0


def split_by_account(groups: np.ndarray, fractions=(0.6, 0.2), seed: int = 0):
    """Disjoint account ids for train/validation/test.

    Splitting rows instead would put windows from the same account on both
    sides, and adjacent windows share almost all their history.
    """
    accounts = np.unique(groups)
    rng = np.random.default_rng(seed)
    rng.shuffle(accounts)

    first = int(len(accounts) * fractions[0])
    second = first + int(len(accounts) * fractions[1])
    parts = (accounts[:first], accounts[first:second], accounts[second:])
    return tuple(np.isin(groups, part) for part in parts)


def train(x: np.ndarray, y: np.ndarray, groups: np.ndarray, config: TrainConfig | None = None):
    config = config or TrainConfig()
    torch.manual_seed(config.seed)

    train_mask, valid_mask, test_mask = split_by_account(groups, seed=config.seed)
    for name, mask in (("train", train_mask), ("validation", valid_mask), ("test", test_mask)):
        if y[mask].sum() == 0:
            raise ValueError(f"{name} split has no positives; simulate more accounts")

    train_set = SequenceDataset(x[train_mask], y[train_mask])
    # Validation and test are normalised with the training statistics.
    valid_set = SequenceDataset(x[valid_mask], y[valid_mask], train_set.mean, train_set.std)
    test_set = SequenceDataset(x[test_mask], y[test_mask], train_set.mean, train_set.std)

    loader = DataLoader(train_set, batch_size=config.batch_size, shuffle=True)
    model = RiskGRU(n_channels=x.shape[-1], hidden=config.hidden)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=positive_weight(train_set.y))
    optimiser = torch.optim.Adam(model.parameters(), lr=config.learning_rate)

    best_ap, best_state, waited = -1.0, None, 0
    history = []

    for epoch in range(config.epochs):
        model.train()
        total = 0.0
        for batch_x, batch_y in loader:
            optimiser.zero_grad()
            loss = loss_fn(model(batch_x), batch_y)
            loss.backward()
            optimiser.step()
            total += loss.item() * len(batch_y)

        valid_ap = evaluate(model, valid_set)
        history.append({"epoch": epoch, "loss": total / len(train_set), "valid_ap": valid_ap})

        if valid_ap > best_ap:
            best_ap, waited = valid_ap, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            waited += 1
            if waited >= config.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, {
        "validation_ap": best_ap,
        "test_ap": evaluate(model, test_set),
        "test_positives": int(test_set.y.sum().item()),
        "test_rows": len(test_set),
        "epochs_run": len(history),
        "history": history,
    }


@torch.no_grad()
def evaluate(model: nn.Module, dataset: SequenceDataset) -> float:
    model.eval()
    scores = torch.sigmoid(model(dataset.x)).numpy()
    labels = dataset.y.numpy()
    if labels.sum() == 0:
        return float("nan")
    return float(average_precision_score(labels, scores))
