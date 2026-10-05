"""tgseq compare — run the GRU and the summary-statistics baseline on one dataset."""
from __future__ import annotations

import argparse
import json
import sys

from tgrisk.simulate import SimulationConfig, simulate

