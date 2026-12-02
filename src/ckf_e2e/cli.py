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


def _probe(args: argparse.Namespace) -> int:
    from ckf_e2e import probe

    old, new = probe.load_version(args.name, args.old), probe.load_version(args.name, args.new)
    X, _ = probe.held_out()
    row = probe.pick_row(old, new, X)
    tally = probe.run(args.url, args.model, row, args.requests)
    print(probe.report(tally, row, args.old, args.new))
    if args.expect is not None:
        lo, hi = tally.interval()
        if not lo <= args.expect <= hi:
            print(f"expected {args.expect:.0%} to reach version {args.new}: it didn't")
            return 1
        print(f"consistent with the expected {args.expect:.0%}")
    return 0


def _compare(args: argparse.Namespace) -> int:
    import json

    from ckf_e2e import probe

    X, y = probe.held_out()
    old, new = probe.load_version(args.name, args.old), probe.load_version(args.name, args.new)
    print(json.dumps(probe.compare(old, new, X, y, args.threshold), indent=2))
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

    pr = sub.add_parser("probe", help="send one row N times and count which version answered")
    pr.add_argument("--url", required=True, help="the InferenceService URL (status.url)")
    pr.add_argument("--old", required=True, help="registered version currently serving")
    pr.add_argument("--new", required=True, help="registered version in the canary")
    pr.add_argument("-n", "--requests", type=int, default=200)
    pr.add_argument("--expect", type=float, help="fail unless this share fits the 95%% interval")
    pr.add_argument("--model", default=MODEL_NAME, help="served model name (the ISVC's name)")
    pr.add_argument("--name", default=MODEL_NAME, help="registered model in MLflow")
    pr.set_defaults(func=_probe)

    c = sub.add_parser("compare", help="test-set metrics of two versions and decisions that flip")
    c.add_argument("--old", required=True)
    c.add_argument("--new", required=True)
    c.add_argument("--threshold", type=float, default=0.5)
    c.add_argument("--name", default=MODEL_NAME, help="registered model in MLflow")
    c.set_defaults(func=_compare)
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
