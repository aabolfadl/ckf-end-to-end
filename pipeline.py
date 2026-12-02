"""Kubeflow Pipelines v2: prepare, train, evaluate, gate, then register in MLflow.

    python pipeline.py            # compile to pipeline.yaml
    python pipeline.py --check    # fail if pipeline.yaml is out of date

Every step is a lightweight Python component on ``python:3.11-slim`` (the Python the KServe
sklearn server runs) that installs this repository's ``ckf_e2e`` package, pinned to a release
tag. The training code is therefore the same code the Katib trials run, not a copy pasted
into a component.

Only the last step talks to MLflow. It gets the tracking URI and the MinIO credentials the
Charmed Kubeflow way: two pod labels that select the PodDefaults ``mlflow-server`` sends to
every profile namespace through resource-dispatcher (mlflow-operator track/2.22,
src/poddefaults/):

    mlflow-server-minio: "true"  ->  MLFLOW_TRACKING_URI, MLFLOW_S3_ENDPOINT_URL
    access-minio: "true"         ->  AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY

so no credential is ever written into the pipeline spec.
"""

import argparse
import os
import sys
from pathlib import Path
from typing import NamedTuple

from kfp import compiler, dsl, kubernetes
from kfp.dsl import Dataset, Input, Metrics, Model, Output

VERSION = "0.1.0"
REPOSITORY = "https://github.com/aabolfadl/ckf-end-to-end"
BASE_IMAGE = "python:3.11-slim"

# What each step pip-installs. Override at compile time to test unreleased code, for example
# CKF_E2E_PACKAGE=/path/to/checkout for a local run (see rehearsal/).
PACKAGE = os.environ.get(
    "CKF_E2E_PACKAGE", f"ckf-e2e @ {REPOSITORY}/archive/refs/tags/v{VERSION}.tar.gz"
)


def _with_extra(package: str, extra: str) -> str:
    """'ckf-e2e @ URL' -> 'ckf-e2e[extra] @ URL'; a bare path or URL gets a name added."""
    if " @ " in package:
        name, url = package.split(" @ ", 1)
        return f"{name}[{extra}] @ {url}"
    url = package if "://" in package else Path(package).resolve().as_uri()
    return f"ckf-e2e[{extra}] @ {url}"


PACKAGES = [PACKAGE]
PACKAGES_WITH_MLFLOW = [_with_extra(PACKAGE, "mlflow")]

PODDEFAULT_LABELS = {"mlflow-server-minio": "true", "access-minio": "true"}


@dsl.component(base_image=BASE_IMAGE, packages_to_install=PACKAGES)
def prepare_data(
    data_url: str,
    test_size: float,
    seed: int,
    train: Output[Dataset],
    test: Output[Dataset],
):
    """Load the dataset (the packaged copy when data_url is empty) and split it."""
    from ckf_e2e import data

    df = data.load(data_url)
    train_df, test_df = data.split(df, test_size=test_size, seed=seed)
    train_df.to_csv(train.path, index=False)
    test_df.to_csv(test.path, index=False)
    for artifact, frame in ((train, train_df), (test, test_df)):
        artifact.metadata["rows"] = len(frame)
        artifact.metadata["positive_rate"] = round(float(frame[data.TARGET].mean()), 4)


@dsl.component(base_image=BASE_IMAGE, packages_to_install=PACKAGES)
def train_model(
    train: Input[Dataset],
    learning_rate: float,
    max_leaf_nodes: int,
    seed: int,
    trained_model: Output[Model],
):
    """Fit the model on the training rows and save it with joblib."""
    import pandas as pd

    from ckf_e2e import data, model

    X, y = data.xy(pd.read_csv(train.path))
    hp = model.Hyperparameters(learning_rate=learning_rate, max_leaf_nodes=max_leaf_nodes)
    est = model.fit(X, y, hp, seed)
    model.save(est, trained_model.path)
    trained_model.metadata.update(
        {"framework": "scikit-learn", "boosting_iterations": int(est.n_iter_), **hp.as_dict()}
    )


@dsl.component(base_image=BASE_IMAGE, packages_to_install=PACKAGES)
def evaluate_model(
    test: Input[Dataset],
    trained_model: Input[Model],
    threshold: float,
    metrics: Output[Metrics],
) -> NamedTuple("EvaluateOutputs", [("roc_auc", float)]):
    """Score the held-out test rows; report ranking and decision metrics."""
    from collections import namedtuple

    import pandas as pd

    from ckf_e2e import data, evaluate, model

    X, y = data.xy(pd.read_csv(test.path))
    scores = evaluate.positive_scores(model.load(trained_model.path), X)
    results = evaluate.metrics(y, scores, threshold)
    for name, value in results.items():
        metrics.log_metric(name, round(value, 6))
    return namedtuple("EvaluateOutputs", ["roc_auc"])(results["roc_auc"])


@dsl.component(base_image=BASE_IMAGE, packages_to_install=PACKAGES_WITH_MLFLOW)
def register_model(
    trained_model: Input[Model],
    test: Input[Dataset],
    metrics: Input[Metrics],
    learning_rate: float,
    max_leaf_nodes: int,
    seed: int,
    threshold: float,
    experiment_name: str,
    registered_model_name: str,
    kfp_run_id: str,
) -> NamedTuple("RegisterOutputs", [("version", str), ("storage_uri", str)]):
    """Log the run to MLflow and register the model; return the version and its S3 URI."""
    from collections import namedtuple

    import pandas as pd

    from ckf_e2e import data, model, registry

    X, _ = data.xy(pd.read_csv(test.path))
    result = registry.log_and_register(
        model.load(trained_model.path),
        X_example=X[:5],
        params={
            "learning_rate": learning_rate,
            "max_leaf_nodes": max_leaf_nodes,
            "seed": seed,
            "threshold": threshold,
        },
        metrics={f"test_{k}": float(v) for k, v in metrics.metadata.items()},
        tags={"kfp_run_id": kfp_run_id},
        experiment_name=experiment_name,
        registered_model_name=registered_model_name,
    )
    print(f"registered {registered_model_name} version {result.version}: {result.storage_uri}")
    return namedtuple("RegisterOutputs", ["version", "storage_uri"])(
        result.version, result.storage_uri
    )


@dsl.component(base_image=BASE_IMAGE)
def quality_gate(roc_auc: float, min_roc_auc: float):
    """Fail the run, loudly, when the model is not good enough to register."""
    if roc_auc < min_roc_auc:
        raise SystemExit(f"not registered: test ROC AUC {roc_auc:.4f} is below {min_roc_auc:.4f}")
    print(f"test ROC AUC {roc_auc:.4f} clears the bar of {min_roc_auc:.4f}")


class PipelineOutputs(NamedTuple):
    """What a run hands back: the model version it registered, and where KServe can get it."""

    version: str
    storage_uri: str


@dsl.pipeline(
    name="credit-default",
    description="Train a credit-default model and register it in MLflow if it beats the bar.",
)
def credit_default(
    learning_rate: float = 0.1,
    max_leaf_nodes: int = 31,
    data_url: str = "",
    test_size: float = 0.2,
    seed: int = 42,
    threshold: float = 0.5,
    min_roc_auc: float = 0.75,
    experiment_name: str = "credit-default",
    registered_model_name: str = "credit-default",
) -> PipelineOutputs:
    prepared = prepare_data(data_url=data_url, test_size=test_size, seed=seed)
    prepared.set_display_name("prepare data")

    trained = train_model(
        train=prepared.outputs["train"],
        learning_rate=learning_rate,
        max_leaf_nodes=max_leaf_nodes,
        seed=seed,
    )
    trained.set_display_name("train").set_cpu_request("1").set_memory_request("1Gi")

    evaluated = evaluate_model(
        test=prepared.outputs["test"],
        trained_model=trained.outputs["trained_model"],
        threshold=threshold,
    )
    evaluated.set_display_name("evaluate")

    # A gate task rather than dsl.If/dsl.Else. The KFP backend would evaluate either, but
    # kfp.local 2.16.1 can't evaluate a condition on an upstream task's output: with If/Else
    # it runs both branches, and with a root-level If it skips the branch and still reports
    # SUCCESS. A failing gate behaves the same on Charmed Kubeflow and in rehearsal/.
    gate = quality_gate(roc_auc=evaluated.outputs["roc_auc"], min_roc_auc=min_roc_auc)
    gate.set_display_name("quality gate")

    registered = register_model(
        trained_model=trained.outputs["trained_model"],
        test=prepared.outputs["test"],
        metrics=evaluated.outputs["metrics"],
        learning_rate=learning_rate,
        max_leaf_nodes=max_leaf_nodes,
        seed=seed,
        threshold=threshold,
        experiment_name=experiment_name,
        registered_model_name=registered_model_name,
        kfp_run_id=dsl.PIPELINE_JOB_ID_PLACEHOLDER,
    ).after(gate)
    # Registering is a side effect: a cache hit would skip it and return a stale version.
    registered.set_display_name("register in MLflow").set_caching_options(False)
    for key, value in PODDEFAULT_LABELS.items():
        kubernetes.add_pod_label(registered, key, value)

    return PipelineOutputs(registered.outputs["version"], registered.outputs["storage_uri"])


COMPILED = Path(__file__).with_name("pipeline.yaml")


def compile_to(path: Path) -> None:
    compiler.Compiler().compile(credit_default, str(path))


def main() -> int:
    parser = argparse.ArgumentParser(description="Compile the pipeline to pipeline.yaml.")
    parser.add_argument("--check", action="store_true", help="fail if pipeline.yaml is stale")
    parser.add_argument("--output", type=Path, default=COMPILED)
    args = parser.parse_args()
    if args.check:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            fresh = Path(tmp) / "pipeline.yaml"
            compile_to(fresh)
            if fresh.read_text() != COMPILED.read_text():
                print("pipeline.yaml is out of date: run `python pipeline.py`", file=sys.stderr)
                return 1
        print("pipeline.yaml is up to date")
        return 0
    compile_to(args.output)
    print(f"compiled to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
