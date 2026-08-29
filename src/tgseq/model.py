"""A small GRU. With a few hundred positives, small is the whole design."""
from __future__ import annotations

import torch
from torch import nn


class RiskGRU(nn.Module):
