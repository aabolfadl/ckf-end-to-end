"""cluster.py against an in-memory stand-in for the custom objects API."""

import copy
from pathlib import Path

import pytest
import yaml
from kubernetes.client.exceptions import ApiException

from ckf_e2e import cluster, manifests

ROOT = Path(__file__).resolve().parents[1]


class FakeApi:
    def __init__(self):
        self.objects = {}
        self.version = 0

    def _key(self, group, version, namespace, plural, name):
        return (group, version, namespace, plural, name)

    def get_namespaced_custom_object(self, group, version, namespace, plural, name):
        try:
            return copy.deepcopy(self.objects[self._key(group, version, namespace, plural, name)])
        except KeyError:
            raise ApiException(status=404) from None

    def create_namespaced_custom_object(self, group, version, namespace, plural, body):
        key = self._key(group, version, namespace, plural, body["metadata"]["name"])
        assert key not in self.objects
        return self._store(key, body, generation=1)

    def replace_namespaced_custom_object(self, group, version, namespace, plural, name, body):
        key = self._key(group, version, namespace, plural, name)
        current = self.objects[key]
        if body["metadata"].get("resourceVersion") != current["metadata"]["resourceVersion"]:
            raise ApiException(status=409)
        return self._store(key, body, generation=current["metadata"]["generation"] + 1)

    def delete_namespaced_custom_object(self, group, version, namespace, plural, name):
        if self.objects.pop(self._key(group, version, namespace, plural, name), None) is None:
            raise ApiException(status=404)

    def _store(self, key, body, generation):
        self.version += 1
        body = copy.deepcopy(body)
        body["metadata"].update(resourceVersion=str(self.version), generation=generation)
        self.objects[key] = body
        return copy.deepcopy(body)


def isvc(template, uri="s3://mlflow/1/abc/artifacts/model"):
    return yaml.safe_load(manifests.render((ROOT / "kserve" / template).read_text(), uri))


def test_apply_creates_then_replaces_so_removed_fields_disappear():
    api = FakeApi()
    canary = cluster.apply(api, isvc("canary.yaml"), "alice")
    assert canary["spec"]["predictor"]["canaryTrafficPercent"] == 10
    promoted = cluster.apply(api, isvc("promote.yaml"), "alice")
    assert "canaryTrafficPercent" not in promoted["spec"]["predictor"]
    assert promoted["metadata"]["generation"] == 2


def test_experiments_are_created_once():
    api = FakeApi()
    exp = yaml.safe_load((ROOT / "katib" / "experiment.yaml").read_text())
    first = cluster.apply(api, exp, "alice")
    changed = copy.deepcopy(exp)
    changed["spec"]["maxTrialCount"] = 99
    assert cluster.apply(api, changed, "alice") == first


def test_apply_refuses_unknown_kinds():
    with pytest.raises(ValueError, match="don't know how to apply"):
        cluster.apply(FakeApi(), {"apiVersion": "v1", "kind": "Pod", "metadata": {}}, "x")


def test_delete_is_idempotent():
    api = FakeApi()
    doc = isvc("isvc.yaml")
    cluster.apply(api, doc, "alice")
    cluster.delete(api, doc, "alice")
    cluster.delete(api, doc, "alice")
    assert cluster.get(api, doc, "alice") is None


def finished_experiment():
    return {
        "status": {
            "conditions": [
                {"type": "Created", "status": "True"},
                {"type": "Running", "status": "False"},
                {"type": "Succeeded", "status": "True"},
            ],
            "currentOptimalTrial": {
                "bestTrialName": "credit-default-tune-x7k2",
                "parameterAssignments": [
                    {"name": "learning_rate", "value": "0.0473"},
                    {"name": "max_leaf_nodes", "value": "14"},
                ],
                "observation": {
                    "metrics": [
                        {"name": "roc_auc", "latest": "0.7871", "max": "0.7871", "min": "0.7871"},
                        {"name": "log_loss", "latest": "0.425", "max": "0.425", "min": "0.425"},
                    ]
                },
            },
        }
    }


def test_optimal_trial():
    obj = finished_experiment()
    assert cluster.experiment_finished(obj)
    params, metrics = cluster.optimal_trial(obj)
    assert params == {"learning_rate": "0.0473", "max_leaf_nodes": "14"}
    assert metrics["roc_auc"] == 0.7871


def test_failed_experiment_stops_the_wait():
    obj = {"status": {"conditions": [{"type": "Failed", "status": "True", "message": "boom"}]}}
    with pytest.raises(cluster.Failed, match="boom"):
        cluster.experiment_finished(obj)


def isvc_status(generation, observed, ready, traffic):
    return {
        "metadata": {"generation": generation},
        "status": {
            "observedGeneration": observed,
            "conditions": [{"type": "Ready", "status": "True" if ready else "False"}],
            "address": {"url": "http://credit-default.alice.svc.cluster.local"},
            "components": {"predictor": {"traffic": traffic}},
        },
    }


CANARY_TRAFFIC = [
    {
        "revisionName": "credit-default-predictor-00002",
        "percent": 10,
        "latestRevision": True,
        "tag": "latest",
    },
    {
        "revisionName": "credit-default-predictor-00001",
        "percent": 90,
        "latestRevision": False,
        "tag": "prev",
    },
]


def test_canary_counts_as_rolled_out_only_when_reconciled():
    done = cluster.rolled_out(10)
    assert done(isvc_status(2, 2, True, CANARY_TRAFFIC))
    assert not done(isvc_status(2, 1, True, CANARY_TRAFFIC))  # still the old generation
    assert not done(isvc_status(2, 2, False, CANARY_TRAFFIC))
    assert not cluster.rolled_out(100)(isvc_status(2, 2, True, CANARY_TRAFFIC))
    assert cluster.url(isvc_status(2, 2, True, [])).endswith(".svc.cluster.local")


def test_wait_polls_until_done_and_times_out():
    api = FakeApi()
    doc = isvc("isvc.yaml")
    cluster.apply(api, doc, "alice")
    calls = []
    with pytest.raises(TimeoutError, match="no conditions yet"):
        cluster.wait(api, doc, "alice", lambda obj: False, timeout=0, sleep=calls.append)
    seen = []

    def done(obj):
        seen.append(obj)
        return len(seen) == 3

    cluster.wait(api, doc, "alice", done, timeout=60, interval=1, sleep=calls.append)
    assert len(seen) == 3 and calls == [1, 1]
