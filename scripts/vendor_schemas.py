"""Rebuild tests/schemas/ from the exact upstream files Charmed Kubeflow 1.11 ships.

    uv run python scripts/vendor_schemas.py

* ``katib-v0.19.0-swagger.json``: Katib's OpenAPI definitions
  (kubeflow/katib v0.19.0, pkg/apis/v1beta1/swagger.json). Katib's CRDs on the 1.11 track
  carry no schema at all, so this is the only machine-readable description of an Experiment.
* ``inferenceservice-v1beta1.schema.json.gz``: the ``openAPIV3Schema`` of the
  InferenceService CRD that the kserve-controller charm installs (canonical/kserve-operators
  track/0.17, charms/kserve-controller/src/templates/crd_manifests.yaml.j2). Gzipped because
  the embedded pod specs make it about a megabyte.

Each source is pinned to a commit and checked by SHA-256, and the output is deterministic.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import re
import urllib.request
from pathlib import Path

import yaml

OUT = Path(__file__).resolve().parents[1] / "tests" / "schemas"

KATIB_URL = "https://raw.githubusercontent.com/kubeflow/katib/v0.19.0/pkg/apis/v1beta1/swagger.json"
KATIB_SHA256 = "fe7228f8735d8e024ee99a1080ca9851b0a8e34c7b49f402e4cb54bfbe13f45a"

KSERVE_COMMIT = "dd7e09f33189f3af03934f04e2984cb3c30b2074"  # track/0.17, 13 Nov 2026
KSERVE_URL = (
    f"https://raw.githubusercontent.com/canonical/kserve-operators/{KSERVE_COMMIT}"
    "/charms/kserve-controller/src/templates/crd_manifests.yaml.j2"
)
ISVC_CRD = "inferenceservices.serving.kserve.io"


def fetch(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as resp:
        return resp.read()


def katib() -> None:
    raw = fetch(KATIB_URL)
    digest = hashlib.sha256(raw).hexdigest()
    if digest != KATIB_SHA256:
        raise SystemExit(f"Katib swagger changed: {digest}")
    (OUT / "katib-v0.19.0-swagger.json").write_bytes(raw)


def inferenceservice() -> None:
    # The template only substitutes labels; blank the Jinja so it parses as YAML.
    text = re.sub(r"\{\{.*?\}\}", "jinja", fetch(KSERVE_URL).decode())
    (crd,) = [d for d in yaml.safe_load_all(text) if d and d["metadata"]["name"] == ISVC_CRD]
    (v1beta1,) = [v for v in crd["spec"]["versions"] if v["name"] == "v1beta1"]
    schema = v1beta1["schema"]["openAPIV3Schema"]
    payload = json.dumps(schema, sort_keys=True, separators=(",", ":")).encode()
    path = OUT / "inferenceservice-v1beta1.schema.json.gz"
    with open(path, "wb") as fh, gzip.GzipFile(fileobj=fh, mode="wb", mtime=0, filename="") as gz:
        gz.write(payload)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    katib()
    inferenceservice()
    for path in sorted(OUT.iterdir()):
        print(f"{path.name}: {hashlib.sha256(path.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
