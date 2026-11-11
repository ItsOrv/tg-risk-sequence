import numpy as np
import pytest
import torch
from tgrisk.simulate import SimulationConfig, simulate

from tgseq.baseline import run_baseline, summarise
from tgseq.data import N_CHANNELS, SequenceDataset, SequenceSpec, build_sequences
from tgseq.model import RiskGRU, positive_weight
from tgseq.train import TrainConfig, split_by_account, train


@pytest.fixture(scope="module")
def sequences():
    frame = simulate(SimulationConfig(n_accounts=80, days=12, seed=0, risk_multiplier=120))
    return build_sequences(frame, SequenceSpec(steps=24, min_history_hours=24, stride_hours=12))


def test_shapes_line_up(sequences):
    x, y, groups = sequences
    assert x.ndim == 3
    assert x.shape[1] == 24
    assert x.shape[2] == N_CHANNELS
    assert len(y) == len(x) == len(groups)


def test_labels_have_both_classes(sequences):
    _, y, _ = sequences
    assert set(np.unique(y)) == {0, 1}


def test_sequences_are_finite(sequences):
    x, _, _ = sequences
    assert np.isfinite(x).all()


def test_resampling_preserves_the_endpoints():
    from tgseq.data import _resample

    values = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    resampled = _resample(values, 3)
    assert resampled[0] == pytest.approx(1.0)
    assert resampled[-1] == pytest.approx(5.0)
    assert len(resampled) == 3


def test_resampling_is_identity_at_matching_length():
    from tgseq.data import _resample

    values = np.array([1.0, 2.0, 3.0])
    np.testing.assert_allclose(_resample(values, 3), values)


def test_dataset_normalisation_survives_a_constant_channel():
    x = np.zeros((10, 5, 3), dtype=np.float32)
    x[:, :, 0] = np.random.default_rng(0).normal(size=(10, 5))
    dataset = SequenceDataset(x, np.zeros(10, dtype=np.int64))
    assert torch.isfinite(dataset.x).all()


def test_validation_uses_training_statistics():
    rng = np.random.default_rng(0)
    train_x = rng.normal(size=(20, 5, 3)).astype(np.float32)
    valid_x = rng.normal(size=(8, 5, 3)).astype(np.float32) + 100

    train_set = SequenceDataset(train_x, np.zeros(20, dtype=np.int64))
    valid_set = SequenceDataset(valid_x, np.zeros(8, dtype=np.int64), train_set.mean, train_set.std)

    np.testing.assert_allclose(valid_set.mean, train_set.mean)
    # If validation had been normalised with its own statistics it would centre
    # on zero and the shift would vanish.
    assert valid_set.x.mean().item() > 5


def test_splits_share_no_accounts(sequences):
    _, _, groups = sequences
    masks = split_by_account(groups, seed=0)
    account_sets = [set(groups[mask]) for mask in masks]

    assert not account_sets[0] & account_sets[1]
    assert not account_sets[0] & account_sets[2]
    assert not account_sets[1] & account_sets[2]


def test_splits_cover_every_row(sequences):
    _, y, groups = sequences
    masks = split_by_account(groups, seed=0)
    assert sum(mask.sum() for mask in masks) == len(y)


def test_positive_weight_reflects_imbalance():
    labels = torch.tensor([0.0] * 90 + [1.0] * 10)
    assert positive_weight(labels).item() == pytest.approx(9.0)


def test_positive_weight_handles_no_positives():
    assert positive_weight(torch.zeros(10)).item() == 1.0


def test_model_output_shape():
    model = RiskGRU(n_channels=3, hidden=8)
    output = model(torch.randn(4, 12, 3))
    assert output.shape == (4,)


def test_model_learns_a_separable_signal():
    """A planted signal must be learnable, otherwise the loop is broken."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(900, 16, 3)).astype(np.float32)
    # A signal spread over the whole sequence, not one timestep: the point is
    # that the loop optimises, not that a GRU can memorise a single position.
    y = (x[:, :, 0].mean(axis=1) > 0).astype(np.int64)
    groups = np.arange(900)

    _, report = train(x, y, groups, TrainConfig(epochs=20, hidden=16, seed=0))
    assert report["test_ap"] > 0.85


def test_training_refuses_a_split_without_positives():
    x = np.zeros((30, 8, 3), dtype=np.float32)
    y = np.zeros(30, dtype=np.int64)
    with pytest.raises(ValueError, match="no positives"):
        train(x, y, np.arange(30), TrainConfig(epochs=1))


def test_summaries_have_six_stats_per_channel(sequences):
    x, _, _ = sequences
    assert summarise(x).shape == (len(x), x.shape[2] * 6)


def test_baseline_runs_and_reports_prevalence(sequences):
    x, y, groups = sequences
    report = run_baseline(x, y, groups, seed=0, max_iter=25)
    assert 0 < report["prevalence"] < 1
    assert report["test_rows"] > 0
    assert 0 <= report["test_ap"] <= 1


def test_spec_rejects_nonsense():
    with pytest.raises(ValueError, match="steps"):
        SequenceSpec(steps=1)
    with pytest.raises(ValueError, match="min_history_hours"):
        SequenceSpec(min_history_hours=0)
