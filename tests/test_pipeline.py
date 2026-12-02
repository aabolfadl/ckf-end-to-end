"""The compiled pipeline: up to date, and wired the way Charmed Kubeflow expects."""

import importlib
import re
import sys
from pathlib import Path

import pytest
import yaml

import ckf_e2e
from ckf_e2e import model

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def pipeline_module():
    sys.path.insert(0, str(ROOT))
    import pipeline

    return importlib.reload(pipeline)


@pytest.fixture(scope="module")
def spec(pipeline_module, tmp_path_factory):
    out = tmp_path_factory.mktemp("compiled") / "pipeline.yaml"
    pipeline_module.compile_to(out)
    docs = list(yaml.safe_load_all(out.read_text()))
    return {"text": out.read_text(), "pipeline": docs[0], "platform": docs[1]}


def test_committed_yaml_is_up_to_date(spec):
    assert (ROOT / "pipeline.yaml").read_text() == spec["text"], "run `python pipeline.py`"


def test_steps_install_this_release(pipeline_module, spec):
    assert ckf_e2e.__version__ == pipeline_module.VERSION
    tag_url = f"archive/refs/tags/v{ckf_e2e.__version__}.tar.gz"
    executors = spec["pipeline"]["deploymentSpec"]["executors"]
    for name, executor in executors.items():
        if name == "exec-quality-gate":
            continue  # needs nothing beyond kfp itself
        command = " ".join(executor["container"]["command"])
        assert tag_url in command, name
        assert executor["container"]["image"] == "python:3.11-slim"


def test_only_the_register_step_gets_mlflow_credentials(spec):
    executors = spec["platform"]["platforms"]["kubernetes"]["deploymentSpec"]["executors"]
    assert set(executors) == {"exec-register-model"}
    labels = executors["exec-register-model"]["podMetadata"]["labels"]
    assert labels == {"mlflow-server-minio": "true", "access-minio": "true"}


def test_no_credentials_in_the_spec(spec):
    assert not re.search(r"AWS_SECRET_ACCESS_KEY|AWS_ACCESS_KEY_ID|minio123", spec["text"])


def test_registering_is_never_cached(spec):
    tasks = spec["pipeline"]["root"]["dag"]["tasks"]
    assert tasks["register-model"]["cachingOptions"] == {}
    for name in ("prepare-data", "train-model", "evaluate-model"):
        assert tasks[name]["cachingOptions"] == {"enableCache": True}


def test_register_waits_for_the_gate(spec):
    tasks = spec["pipeline"]["root"]["dag"]["tasks"]
    assert "quality-gate" in tasks["register-model"]["dependentTasks"]


def test_defaults_are_version_one(spec):
    params = spec["pipeline"]["root"]["inputDefinitions"]["parameters"]
    hp = model.Hyperparameters()
    assert params["learning_rate"]["defaultValue"] == hp.learning_rate
    assert params["max_leaf_nodes"]["defaultValue"] == hp.max_leaf_nodes


def test_run_outputs_the_registered_version(spec):
    outputs = spec["pipeline"]["root"]["outputDefinitions"]["parameters"]
    assert set(outputs) == {"version", "storage_uri"}
