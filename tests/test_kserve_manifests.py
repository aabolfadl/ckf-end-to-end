"""kserve/*.yaml: valid for KServe 0.17, and the canary differs only where it should."""

from pathlib import Path

import pytest
import yaml

from ckf_e2e import cli, manifests

from . import openapi

ROOT = Path(__file__).resolve().parents[1]
V1 = "s3://mlflow/1/aaaa/artifacts/model"
V2 = "s3://mlflow/1/bbbb/artifacts/model"


def rendered(name: str, uri: str) -> dict:
    return yaml.safe_load(manifests.render((ROOT / "kserve" / name).read_text(), uri))


@pytest.fixture(scope="module")
def isvc_schema():
    return openapi.strict(openapi.load("inferenceservice-v1beta1.schema.json.gz"))


@pytest.mark.parametrize("name", ["isvc.yaml", "canary.yaml", "promote.yaml"])
def test_manifest_matches_the_crd(name, isvc_schema):
    assert openapi.errors(rendered(name, V1), isvc_schema) == []


def test_schema_check_catches_a_typo(isvc_schema):
    doc = rendered("isvc.yaml", V1)
    doc["spec"]["predictor"]["canaryTrafficPercentage"] = 10
    assert any("canaryTrafficPercentage" in e for e in openapi.errors(doc, isvc_schema))


def test_canary_is_version_one_plus_a_split():
    base, canary = rendered("isvc.yaml", V1), rendered("canary.yaml", V2)
    assert canary["spec"]["predictor"].pop("canaryTrafficPercent") == 10
    assert canary["spec"]["predictor"]["model"].pop("storageUri") == V2
    base["spec"]["predictor"]["model"].pop("storageUri")
    assert canary == base


def test_promote_is_version_one_with_a_new_model():
    assert rendered("promote.yaml", V2) == rendered("isvc.yaml", V2)


def test_the_predictor_is_wired_for_ckf():
    predictor = rendered("isvc.yaml", V1)["spec"]["predictor"]
    assert predictor["serviceAccountName"] == "kserve-controller-s3"
    assert predictor["model"]["modelFormat"] == {"name": "sklearn"}
    assert {"name": "PREDICT_PROBA", "value": "true"} in predictor["model"]["env"]
    # Both revisions must stay up during the canary, or 10% of requests hit a cold start.
    assert predictor["minReplicas"] >= 1


def test_render_refuses_an_mlflow_uri():
    with pytest.raises(ValueError, match="models:/ URIs must be resolved"):
        manifests.render("uri: ${MODEL_URI}", "models:/credit-default/2")


def test_render_command(capsys):
    assert cli.main(["render", str(ROOT / "kserve" / "canary.yaml"), "--model-uri", V2]) == 0
    doc = yaml.safe_load(capsys.readouterr().out)
    assert doc["spec"]["predictor"]["model"]["storageUri"] == V2
