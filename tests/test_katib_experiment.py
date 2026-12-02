"""katib/experiment.yaml: valid for Katib 0.19, and consistent with the trial command."""

import re
from pathlib import Path

import pytest
import yaml

import ckf_e2e
from ckf_e2e import cli, trial

from . import openapi

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = yaml.safe_load((ROOT / "katib" / "experiment.yaml").read_text())
SPEC = EXPERIMENT["spec"]
JOB = SPEC["trialTemplate"]["trialSpec"]
POD = JOB["spec"]["template"]


@pytest.fixture(scope="module")
def katib_schema():
    swagger = openapi.load("katib-v0.19.0-swagger.json")
    definitions = openapi.strict(swagger["definitions"])
    # Kubernetes types the Katib spec refers to but doesn't define; trialSpec is checked below.
    for external in (
        "v1.Container",
        "v1.HTTPGetAction",
        "v1.ListMeta",
        "v1.ObjectMeta",
        "v1.Time",
        "v1.unstructured.Unstructured",
    ):
        definitions[external] = {}
    return {"$ref": "#/definitions/v1beta1.Experiment", "definitions": definitions}


def test_experiment_matches_katib_schema(katib_schema):
    assert openapi.errors(EXPERIMENT, katib_schema) == []


def test_schema_check_catches_a_typo(katib_schema):
    broken = {**EXPERIMENT, "spec": {**SPEC, "maxTrialCounts": 3}}
    assert any("maxTrialCounts" in e for e in openapi.errors(broken, katib_schema))


def test_metric_names_are_what_the_trial_prints():
    assert SPEC["objective"]["objectiveMetricName"] == trial.OBJECTIVE
    assert tuple(SPEC["objective"]["additionalMetricNames"]) == trial.ADDITIONAL
    assert SPEC["metricsCollectorSpec"]["collector"]["kind"] == "StdOut"


def test_trial_parameters_line_up():
    declared = {p["name"] for p in SPEC["parameters"]}
    trial_params = {tp["name"]: tp["reference"] for tp in SPEC["trialTemplate"]["trialParameters"]}
    assert set(trial_params.values()) == declared
    used = set(re.findall(r"\$\{trialParameters\.(\w+)\}", yaml.safe_dump(JOB)))
    assert used == set(trial_params)


def primary_container():
    name = SPEC["trialTemplate"]["primaryContainerName"]
    (container,) = [c for c in POD["spec"]["containers"] if c["name"] == name]
    return container


def test_trial_command_parses_with_the_real_cli():
    """Fill in sample values and parse the command with ckf_e2e's own argument parser."""
    command = primary_container()["command"]
    assert command[:3] == ["python", "-m", "ckf_e2e"]
    filled = [
        arg.replace("${trialParameters.learningRate}", "0.05").replace(
            "${trialParameters.maxLeafNodes}", "16"
        )
        for arg in command[3:]
    ]
    args = cli.parser().parse_args(filled)
    assert (args.command, args.learning_rate, args.max_leaf_nodes) == ("trial", 0.05, 16)


def test_trial_pods_skip_the_istio_sidecar():
    assert POD["metadata"]["annotations"]["sidecar.istio.io/inject"] == "false"


def test_install_pins_this_release_into_the_shared_volume():
    (install,) = POD["spec"]["initContainers"]
    url = install["command"][-1]
    assert url.endswith(f"/archive/refs/tags/v{ckf_e2e.__version__}.tar.gz")
    assert "--target=/deps" in install["command"]
    env = {e["name"]: e["value"] for e in primary_container()["env"]}
    assert env["PYTHONPATH"] == "/deps"
    mounts = {m["name"] for c in (install, primary_container()) for m in c["volumeMounts"]}
    assert mounts == {v["name"] for v in POD["spec"]["volumes"]}


def test_job_does_not_retry_a_failed_trial():
    assert JOB["spec"]["backoffLimit"] == 0
    assert POD["spec"]["restartPolicy"] == "Never"
