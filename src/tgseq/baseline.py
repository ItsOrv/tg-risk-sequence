"""The comparison the whole repo exists for.

Same simulation, same accounts, same labels, same split. The only thing that
changes is the representation: a gradient boosting model gets summary
statistics per channel, the GRU gets the sequence. Anything else and the
comparison is not about representation at all.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score

from .train import split_by_account


def summarise(x: np.ndarray) -> np.ndarray:
    """Per-channel summaries: the hand-built features, computed mechanically."""
    mean = x.mean(axis=1)
    minimum = x.min(axis=1)
    maximum = x.max(axis=1)
    deviation = x.std(axis=1)
    last = x[:, -1, :]
    first_half = x[:, : x.shape[1] // 2, :].mean(axis=1)
    second_half = x[:, x.shape[1] // 2:, :].mean(axis=1)
    drift = second_half - first_half

    return np.concatenate([mean, minimum, maximum, deviation, last, drift], axis=1)


def run_baseline(x: np.ndarray, y: np.ndarray, groups: np.ndarray, seed: int = 0,
                 max_iter: int = 300) -> dict:
    train_mask, valid_mask, test_mask = split_by_account(groups, seed=seed)
    features = summarise(x)

    # The GRU gets a validation split for early stopping, so the baseline is
    # trained on train+validation to keep the data budget the same.
    fit_mask = train_mask | valid_mask

    model = HistGradientBoostingClassifier(
        max_iter=max_iter,
        learning_rate=0.06,
        max_leaf_nodes=15,
        min_samples_leaf=40,
        l2_regularization=1.0,
        class_weight="balanced",
        random_state=seed,
    )
    model.fit(features[fit_mask], y[fit_mask])
    scores = model.predict_proba(features[test_mask])[:, 1]

    return {
        "test_ap": float(average_precision_score(y[test_mask], scores)),
        "test_positives": int(y[test_mask].sum()),
        "test_rows": int(test_mask.sum()),
        "prevalence": float(y[test_mask].mean()),
    }
