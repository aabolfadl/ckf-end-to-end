"""Drive Katib and KServe from a notebook, with the YAML in this repository.

Why not the Katib and KServe SDKs? ``kubeflow-katib`` 0.19 needs protobuf<5 and ``kfp``
2.16 needs protobuf 6, so they can't share a notebook environment (the CKF UATs keep one
requirements file per notebook for this reason). The plain Kubernetes client is already
there with kfp, and applying the repository's YAML means the notebook, the runbook's kubectl
commands and the tests all use the same manifests.

The notebook's service account (``default-editor``) may create Experiments and
InferenceServices in its own profile namespace, so no extra RBAC is needed.
"""

from __future__ import annotations

import copy
import time
from collections.abc import Callable
from pathlib import Path

SERVICE_ACCOUNT_NAMESPACE = Path("/var/run/secrets/kubernetes.io/serviceaccount/namespace")

# (apiVersion, kind) -> (group, version, plural)
RESOURCES = {
    ("kubeflow.org/v1beta1", "Experiment"): ("kubeflow.org", "v1beta1", "experiments"),
    ("serving.kserve.io/v1beta1", "InferenceService"): (
        "serving.kserve.io",
        "v1beta1",
        "inferenceservices",
    ),
}
# A Katib Experiment's spec can't be changed after creation; to rerun, delete it first.
CREATE_ONLY = {"Experiment"}


class Failed(RuntimeError):
    """The resource reached a terminal failure; waiting longer won't help."""


def current_namespace() -> str:
    """The profile namespace this notebook runs in."""
    return SERVICE_ACCOUNT_NAMESPACE.read_text().strip()


def custom_objects_api():
    from kubernetes import client, config

    try:
        config.load_incluster_config()
    except config.ConfigException:
        config.load_kube_config()
    return client.CustomObjectsApi()


def _coordinates(doc: dict) -> tuple[str, str, str]:
    try:
        return RESOURCES[(doc["apiVersion"], doc["kind"])]
    except KeyError:
        raise ValueError(f"don't know how to apply {doc['apiVersion']} {doc['kind']}") from None


def get(api, doc: dict, namespace: str) -> dict | None:
    from kubernetes.client.exceptions import ApiException

    group, version, plural = _coordinates(doc)
    try:
        return api.get_namespaced_custom_object(
            group, version, namespace, plural, doc["metadata"]["name"]
        )
    except ApiException as e:
        if e.status == 404:
            return None
        raise


def apply(api, doc: dict, namespace: str) -> dict:
    """Create the object, or replace it (like kubectl replace) if it already exists.

    Replace rather than merge-patch, so that a field removed from the YAML is removed from
    the cluster too: promoting a canary is exactly "canaryTrafficPercent is gone".
    """
    group, version, plural = _coordinates(doc)
    current = get(api, doc, namespace)
    if current is None:
        return api.create_namespaced_custom_object(group, version, namespace, plural, doc)
    if doc["kind"] in CREATE_ONLY:
        return current
    desired = copy.deepcopy(doc)
    desired["metadata"]["resourceVersion"] = current["metadata"]["resourceVersion"]
    return api.replace_namespaced_custom_object(
        group, version, namespace, plural, doc["metadata"]["name"], desired
    )


def delete(api, doc: dict, namespace: str) -> None:
    from kubernetes.client.exceptions import ApiException

    group, version, plural = _coordinates(doc)
    try:
        api.delete_namespaced_custom_object(
            group, version, namespace, plural, doc["metadata"]["name"]
        )
    except ApiException as e:
        if e.status != 404:
            raise


def wait(
    api,
    doc: dict,
    namespace: str,
    done: Callable[[dict], bool],
    timeout: float = 1800,
    interval: float = 10,
    sleep: Callable[[float], None] = time.sleep,
) -> dict:
    deadline = time.monotonic() + timeout
    while True:
        obj = get(api, doc, namespace)
        if obj is not None and done(obj):
            return obj
        if time.monotonic() > deadline:
            raise TimeoutError(f"{doc['kind']} {doc['metadata']['name']}: {summary(obj)}")
        sleep(interval)


def _conditions(obj: dict | None) -> dict[str, dict]:
    return {c["type"]: c for c in ((obj or {}).get("status") or {}).get("conditions") or []}


def summary(obj: dict | None) -> str:
    if obj is None:
        return "not found"
    conds = _conditions(obj)
    return ", ".join(f"{t}={c.get('status')}" for t, c in conds.items()) or "no conditions yet"


# Katib ----------------------------------------------------------------------------------


def experiment_finished(obj: dict) -> bool:
    conds = _conditions(obj)
    if conds.get("Failed", {}).get("status") == "True":
        raise Failed(f"experiment failed: {conds['Failed'].get('message', '')}")
    return conds.get("Succeeded", {}).get("status") == "True"


def optimal_trial(obj: dict) -> tuple[dict[str, str], dict[str, float]]:
    """The best trial's parameter assignments and the latest value of each metric."""
    best = obj["status"]["currentOptimalTrial"]
    params = {p["name"]: p["value"] for p in best["parameterAssignments"]}
    metrics = {m["name"]: float(m["latest"]) for m in best["observation"]["metrics"]}
    return params, metrics


# KServe ---------------------------------------------------------------------------------


def predictor_traffic(obj: dict) -> list[dict]:
    status = obj.get("status") or {}
    return ((status.get("components") or {}).get("predictor") or {}).get("traffic") or []


def latest_revision_share(obj: dict) -> int | None:
    for route in predictor_traffic(obj):
        if route.get("latestRevision"):
            return int(route.get("percent", 0))
    return None


def rolled_out(percent: int) -> Callable[[dict], bool]:
    """Ready, reconciled at the current generation, and the newest revision has ``percent``."""

    def done(obj: dict) -> bool:
        ready = _conditions(obj).get("Ready", {}).get("status") == "True"
        current = (obj.get("status") or {}).get("observedGeneration") == obj["metadata"].get(
            "generation"
        )
        return ready and current and latest_revision_share(obj) == percent

    return done


def url(obj: dict) -> str:
    """The cluster-local address (status.address.url), as the CKF UATs use from notebooks."""
    return obj["status"]["address"]["url"]
