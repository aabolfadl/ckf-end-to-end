"""MLflow: log a trained model, register it, and find where a version's files live.

On Charmed Kubeflow the MLflow server runs with ``--no-serve-artifacts`` and an artifact
root of ``s3://mlflow`` (mlflow-operator track/2.22, ``_get_mlflow_serve_env_vars``), so the
client uploads the model straight to MinIO and the registered version points at
``s3://mlflow/<experiment>/<run>/artifacts/model``. KServe's storage initializer can
download that URI as it is, with the credentials in the ``kserve-controller-s3`` service
account. MLflow's own ``models:/`` URIs mean nothing to KServe, which is why
``storage_uri()`` resolves a version to its real location.

Two choices make the logged model servable by KServe's sklearn server, which loads the one
``*.pkl``/``*.joblib`` file it finds with ``joblib.load``:

* ``serialization_format="pickle"``: a plain pickle rather than MLflow's default cloudpickle;
* pinned ``pip_requirements`` taken from the training environment, so the model records the
  exact scikit-learn it needs (the one the server has, see pyproject.toml).
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib.metadata import version

import numpy as np

from ckf_e2e.data import FEATURES

PINNED = ("scikit-learn", "numpy", "scipy")


@dataclass(frozen=True)
class Registered:
    version: str
    storage_uri: str
    run_id: str


def numeric_metrics(metadata: dict, prefix: str = "") -> dict[str, float]:
    """The logged values of a KFP Metrics artifact, ready for mlflow.log_metrics.

    On the KFP backend an input Metrics artifact's metadata also holds its display_name
    ("metrics"), which kfp.local leaves out; anything that isn't a number is skipped.
    """
    return {
        f"{prefix}{name}": float(value)
        for name, value in metadata.items()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    }


def pip_requirements() -> list[str]:
    return [f"{name}=={version(name)}" for name in PINNED]


def log_and_register(
    est,
    *,
    X_example: np.ndarray,
    params: dict,
    metrics: dict[str, float],
    tags: dict[str, str],
    experiment_name: str,
    registered_model_name: str,
) -> Registered:
    import mlflow
    import mlflow.sklearn
    from mlflow.models import infer_signature

    mlflow.set_experiment(experiment_name)
    with mlflow.start_run() as run:
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.set_tags(
            {
                **tags,
                "dataset": "credit-default (OpenML 46919)",
                "feature_order": ",".join(FEATURES),
            }
        )
        info = mlflow.sklearn.log_model(
            est,
            artifact_path="model",
            signature=infer_signature(X_example, est.predict_proba(X_example)),
            input_example=X_example,
            serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_PICKLE,
            pip_requirements=pip_requirements(),
            pyfunc_predict_fn="predict_proba",
            registered_model_name=registered_model_name,
        )
        uri = mlflow.get_artifact_uri("model")
    registered_version = str(info.registered_model_version)
    # Tag the version too, so a KFP run id leads straight to the version it produced.
    client = mlflow.MlflowClient()
    for key, value in tags.items():
        client.set_model_version_tag(registered_model_name, registered_version, key, value)
    return Registered(registered_version, uri, run.info.run_id)


def version_for_run(name: str, kfp_run_id: str) -> str:
    """The model version a given KFP run registered."""
    from mlflow import MlflowClient

    versions = [
        str(v.version)
        for v in MlflowClient().search_model_versions(f"name='{name}'")
        if v.tags.get("kfp_run_id") == kfp_run_id
    ]
    if len(versions) != 1:
        raise LookupError(f"{len(versions)} versions of {name} carry kfp_run_id={kfp_run_id}")
    return versions[0]


def storage_uri(name: str, model_version: str | int) -> str:
    """Where a registered version's files are, in a form KServe can download."""
    from mlflow import MlflowClient

    return MlflowClient().get_model_version_download_uri(name, str(model_version))
