"""Register into a throwaway MLflow (SQLite + local files) and check KServe could serve it."""

from pathlib import Path
from urllib.parse import urlparse

import joblib
import numpy as np
import pytest

from ckf_e2e import data, evaluate, model, registry

mlflow = pytest.importorskip("mlflow")

SKLEARNSERVER_EXTENSIONS = (".joblib", ".pkl", ".pickle")  # kserve v0.17.0 sklearnserver


@pytest.fixture
def tracking(tmp_path, monkeypatch):
    # SQLite holds runs and the registry; artifacts land in ./mlruns, so work in tmp_path.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/mlflow.db")
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/mlflow.db")
    yield tmp_path
    mlflow.set_tracking_uri(None)


@pytest.fixture(scope="module")
def trained():
    train, test = data.split(data.load())
    X, y = data.xy(train)
    Xt, _ = data.xy(test)
    return model.fit(X, y, model.Hyperparameters()), Xt


def register(est, Xt):
    return registry.log_and_register(
        est,
        X_example=Xt[:5],
        params={"learning_rate": 0.1, "max_leaf_nodes": 31},
        metrics={"test_roc_auc": 0.77},
        tags={"kfp_run_id": "test-run"},
        experiment_name="credit-default",
        registered_model_name="credit-default",
    )


def test_registered_model_is_what_sklearnserver_loads(tracking, trained):
    est, Xt = trained
    first = register(est, Xt)
    assert first.version == "1"
    assert first.storage_uri.endswith(f"/{first.run_id}/artifacts/model")
    assert registry.storage_uri("credit-default", 1) == first.storage_uri

    model_dir = Path(urlparse(first.storage_uri).path)
    # sklearnserver insists on exactly one model file in the directory...
    model_files = [p for p in model_dir.iterdir() if p.suffix in SKLEARNSERVER_EXTENSIONS]
    assert [p.name for p in model_files] == ["model.pkl"]
    # ...and loads it with joblib.load, then calls predict_proba when PREDICT_PROBA=true.
    served = joblib.load(model_files[0])
    np.testing.assert_array_equal(served.predict_proba(Xt), est.predict_proba(Xt))

    requirements = (model_dir / "requirements.txt").read_text()
    assert "scikit-learn==1.5.2" in requirements

    assert register(est, Xt).version == "2"


def test_logged_run_carries_lineage(tracking, trained):
    est, Xt = trained
    result = register(est, Xt)
    run = mlflow.get_run(result.run_id)
    assert run.data.tags["kfp_run_id"] == "test-run"
    assert run.data.tags["feature_order"].split(",") == list(data.FEATURES)
    assert run.data.params["max_leaf_nodes"] == "31"
    assert registry.version_for_run("credit-default", "test-run") == result.version
    with pytest.raises(LookupError, match="0 versions"):
        registry.version_for_run("credit-default", "some-other-run")
    pyfunc = mlflow.pyfunc.load_model(f"models:/credit-default/{result.version}")
    np.testing.assert_allclose(pyfunc.predict(Xt[:3]), est.predict_proba(Xt[:3]))
    assert evaluate.positive_scores(est, Xt[:3]).shape == (3,)


def test_numeric_metrics_skips_what_the_kfp_backend_adds():
    # Found on Charmed Kubeflow: the backend's Metrics metadata carries display_name too.
    metadata = {"display_name": "metrics", "roc_auc": 0.7774, "flag_rate": 0.1243, "ok": True}
    assert registry.numeric_metrics(metadata, prefix="test_") == {
        "test_roc_auc": 0.7774,
        "test_flag_rate": 0.1243,
    }
