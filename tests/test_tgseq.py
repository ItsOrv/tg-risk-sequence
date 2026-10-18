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
