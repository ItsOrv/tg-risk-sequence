"""tgseq compare — run the GRU and the summary-statistics baseline on one dataset."""
from __future__ import annotations

import argparse
import json
import sys

from tgrisk.simulate import SimulationConfig, simulate

from .baseline import run_baseline
from .data import SequenceSpec, build_sequences
from .train import TrainConfig, train


def cmd_compare(args) -> int:
    frame = simulate(
        SimulationConfig(
            n_accounts=args.accounts,
            days=args.days,
            seed=args.seed,
            risk_multiplier=args.risk_multiplier,
        )
    )
    x, y, groups = build_sequences(frame, SequenceSpec(steps=args.steps))
    print(f"{len(x):,} sequences, {int(y.sum()):,} positive ({y.mean():.2%})", flush=True)

    _, sequence_report = train(x, y, groups, TrainConfig(epochs=args.epochs, seed=args.seed))
    baseline_report = run_baseline(x, y, groups, seed=args.seed)

    result = {
        "gru": {k: v for k, v in sequence_report.items() if k != "history"},
        "gbdt_on_summaries": baseline_report,
    }
    print(json.dumps(result, indent=2))

    prevalence = baseline_report["prevalence"]
    print(
        f"\nprevalence {prevalence:.4f}"
        f"\nGRU              AP {sequence_report['test_ap']:.4f}"
        f"  ({sequence_report['test_ap'] / prevalence:.2f}x prevalence)"
        f"\nGBDT summaries   AP {baseline_report['test_ap']:.4f}"
        f"  ({baseline_report['test_ap'] / prevalence:.2f}x prevalence)"
    )
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2)
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="tgseq", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("compare", help="sequence model against summary statistics")
    p.add_argument("--accounts", type=int, default=600)
    p.add_argument("--days", type=int, default=40)
    p.add_argument("--risk-multiplier", type=float, default=40.0)
    p.add_argument("--steps", type=int, default=96)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out")
    p.set_defaults(func=cmd_compare)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
