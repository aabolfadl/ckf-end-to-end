"""Fill a model version's location into the InferenceService manifests in kserve/.

The manifests keep one placeholder, ``${MODEL_URI}``, because the S3 path of a model version
is only known once the pipeline has registered it. Everything else in them is fixed, so the
YAML in the repository is what reaches the cluster.
"""

from __future__ import annotations

import string

PLACEHOLDER = "MODEL_URI"
SCHEMES = ("s3://", "gs://", "pvc://", "https://", "hf://")


def render(template: str, model_uri: str) -> str:
    if not model_uri.startswith(SCHEMES):
        raise ValueError(
            f"{model_uri!r} is not a location KServe can download from "
            f"(expected one of {', '.join(SCHEMES)}); MLflow's models:/ URIs must be resolved"
        )
    return string.Template(template).substitute({PLACEHOLDER: model_uri})
