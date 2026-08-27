"""Raw telemetry sequences, not hand-built summaries.

The tabular model in tg-account-risk only worked once whole-history features
were added by hand: how many trust transitions the account had made, and how
often. The question here is whether a sequence model finds that structure by
itself, given the same samples with no aggregation.

Each example is the account's history up to a decision point, downsampled to a
fixed number of steps, with the same label: does it degrade in the next 24h.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset

from tgrisk.simulate import DEGRADED_LEVELS, HEALTHY_LEVELS, TRUST_LEVELS

TRUST_CODE = {level: index for index, level in enumerate(TRUST_LEVELS)}
N_CHANNELS = 3  # score, trust code, flood delta


@dataclass(frozen=True)
class SequenceSpec:
    steps: int = 96          # timesteps kept per example
    horizon_hours: int = 24
    stride_hours: int = 6
    min_history_hours: int = 48

    def __post_init__(self):
        if self.steps < 2:
            raise ValueError("steps must be at least 2")
        if self.min_history_hours < 1:
            raise ValueError("min_history_hours must be positive")


def _resample(values: np.ndarray, steps: int) -> np.ndarray:
    """Linearly index a variable-length history down to a fixed grid.

    Histories grow as an account ages. Padding to the longest would make most
    of the batch padding; this keeps the shape of the trajectory instead of its
    absolute length, which is what the model is being asked about.
    """
    if len(values) == steps:
        return values
    positions = np.linspace(0, len(values) - 1, steps)
    return np.interp(positions, np.arange(len(values)), values)


def build_sequences(frame, spec: SequenceSpec | None = None):
    """Return (X, y, groups): float32 [n, steps, channels], int labels, account ids."""
    spec = spec or SequenceSpec()
    frame = frame.sort_values(["account_id", "recorded_at"])

    first = frame[frame["account_id"] == frame["account_id"].iloc[0]]
    times = first["recorded_at"].to_numpy()
    if len(times) < 2:
        raise ValueError("need at least two samples per account")
    step_seconds = np.median(np.diff(times).astype("timedelta64[s]").astype(float))
    per_hour = 3600.0 / step_seconds

    horizon = max(int(round(spec.horizon_hours * per_hour)), 1)
    stride = max(int(round(spec.stride_hours * per_hour)), 1)
    minimum = max(int(round(spec.min_history_hours * per_hour)), 2)

    healthy, degraded = set(HEALTHY_LEVELS), set(DEGRADED_LEVELS)
    sequences, labels, groups = [], [], []

    for account_id, group in frame.groupby("account_id", sort=True):
        levels = group["trust_level"].astype(str).to_numpy()
        scores = group["score"].to_numpy(dtype=float)
        floods = group["flood_count"].to_numpy(dtype=float)
        codes = np.array([TRUST_CODE[level] for level in levels], dtype=float)
        total = len(group)

        for end in range(minimum, total - horizon + 1, stride):
            if not healthy.issuperset(set(levels[:end])):
                # Once an account has degraded its later history is a different
                # process; the question is about the run-up to the first event.
                break

            history_scores = scores[:end]
            history_codes = codes[:end]
            history_floods = np.diff(floods[:end], prepend=floods[0])

            stacked = np.stack(
                [
                    _resample(history_scores, spec.steps),
                    _resample(history_codes, spec.steps),
                    _resample(history_floods, spec.steps),
                ],
                axis=-1,
            )
            sequences.append(stacked)
            labels.append(int(bool(degraded.intersection(levels[end: end + horizon]))))
            groups.append(account_id)

    if not sequences:
        raise ValueError("no sequences produced; check min_history_hours against the series")

    return (
        np.asarray(sequences, dtype=np.float32),
        np.asarray(labels, dtype=np.int64),
        np.asarray(groups),
    )


class SequenceDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray, mean=None, std=None):
        self.mean = x.reshape(-1, x.shape[-1]).mean(axis=0) if mean is None else mean
        # Guard against a constant channel: flood delta is all zeros for most
        # accounts, and dividing by its standard deviation yields nan.
        raw_std = x.reshape(-1, x.shape[-1]).std(axis=0) if std is None else std
        self.std = np.where(raw_std < 1e-6, 1.0, raw_std)

        self.x = torch.from_numpy((x - self.mean) / self.std).float()
        self.y = torch.from_numpy(y).float()

    def __len__(self):
        return len(self.y)

    def __getitem__(self, index):
        return self.x[index], self.y[index]
