"""Command line: ``python -m ckf_e2e <command>`` (or ``ckf-e2e <command>``).

Commands are small on purpose. Each one is a step you would otherwise type into a notebook
cell, kept here so that it is tested and so the runbook, the notebook and the Katib trial
all run the same code.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ckf_e2e import data, manifests, model, trial

MODEL_NAME = "credit-default"


def _trial(args: argparse.Namespace) -> int:
    hp = model.Hyperparameters(learning_rate=args.learning_rate, max_leaf_nodes=args.max_leaf_nodes)
    # No "word=number" here: Katib would read it as a metric.
    print(f"trial: learning_rate {hp.learning_rate}, max_leaf_nodes {hp.max_leaf_nodes}")
    print(trial.report(trial.run(hp, seed=args.seed, source=args.data)), flush=True)
    return 0


def _resolve_uri(args: argparse.Namespace) -> str:
    if args.model_uri:
        return args.model_uri
    from ckf_e2e import registry  # needs the mlflow extra and MLFLOW_TRACKING_URI

    return registry.storage_uri(args.name, args.version)


def _model_uri(args: argparse.Namespace) -> int:
    print(_resolve_uri(args))
    return 0


def _render(args: argparse.Namespace) -> int:
    sys.stdout.write(manifests.render(Path(args.template).read_text(), _resolve_uri(args)))
    return 0


def _add_model_selector(p: argparse.ArgumentParser) -> None:
    which = p.add_mutually_exclusive_group(required=True)
    which.add_argument("--version", help="registered model version to look up in MLflow")
    which.add_argument("--model-uri", help="use this storage URI instead of asking MLflow")
    p.add_argument("--name", default=MODEL_NAME, help=f"registered model (default {MODEL_NAME})")


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ckf-e2e", description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)

    t = sub.add_parser("trial", help="one Katib trial: train, then print metrics for Katib")
    t.add_argument("--learning-rate", type=float, required=True)
    t.add_argument("--max-leaf-nodes", type=int, required=True)
    t.add_argument("--seed", type=int, default=data.DEFAULT_SEED)
    t.add_argument("--data", default="", help="CSV path or URL (default: the bundled copy)")
    t.set_defaults(func=_trial)

    u = sub.add_parser("model-uri", help="print where a registered version's files are (s3://)")
    _add_model_selector(u)
    u.set_defaults(func=_model_uri)

    r = sub.add_parser("render", help="print a kserve/ manifest with a version's storage URI")
    r.add_argument("template", help="for example kserve/canary.yaml")
    _add_model_selector(r)
    r.set_defaults(func=_render)
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
