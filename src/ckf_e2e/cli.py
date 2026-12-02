"""Command line: ``python -m ckf_e2e <command>`` (or ``ckf-e2e <command>``).

Commands are small on purpose. Each one is a step you would otherwise type into a notebook
cell, kept here so that it is tested and so the runbook, the notebook and the Katib trial
all run the same code.
"""

from __future__ import annotations

import argparse
import sys

from ckf_e2e import data, model, trial


def _trial(args: argparse.Namespace) -> int:
    hp = model.Hyperparameters(learning_rate=args.learning_rate, max_leaf_nodes=args.max_leaf_nodes)
    # No "word=number" here: Katib would read it as a metric.
    print(f"trial: learning_rate {hp.learning_rate}, max_leaf_nodes {hp.max_leaf_nodes}")
    print(trial.report(trial.run(hp, seed=args.seed, source=args.data)), flush=True)
    return 0


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ckf-e2e", description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)

    t = sub.add_parser("trial", help="one Katib trial: train, then print metrics for Katib")
    t.add_argument("--learning-rate", type=float, required=True)
    t.add_argument("--max-leaf-nodes", type=int, required=True)
    t.add_argument("--seed", type=int, default=data.DEFAULT_SEED)
    t.add_argument("--data", default="", help="CSV path or URL (default: the bundled copy)")
    t.set_defaults(func=_trial)
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
