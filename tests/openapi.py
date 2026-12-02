"""Validate manifests against the OpenAPI schemas their controllers publish.

OpenAPI definitions leave ``additionalProperties`` open, so a misspelt field passes silently
(and the API server's pruning would quietly drop it). ``strict()`` closes every object that
declares its properties, which turns a typo into a test failure.
"""

from __future__ import annotations

import copy
import gzip
import json
from pathlib import Path

import jsonschema

SCHEMAS = Path(__file__).with_name("schemas")


def load(name: str) -> dict:
    path = SCHEMAS / name
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as fh:
            return json.load(fh)
    return json.loads(path.read_text())


def strict(schema: dict) -> dict:
    schema = copy.deepcopy(schema)

    def close(node):
        if isinstance(node, dict):
            if (
                "properties" in node
                and "additionalProperties" not in node
                and not node.get("x-kubernetes-preserve-unknown-fields")
            ):
                node["additionalProperties"] = False
            for value in node.values():
                close(value)
        elif isinstance(node, list):
            for value in node:
                close(value)

    close(schema)
    return schema


def errors(instance: dict, schema: dict) -> list[str]:
    validator = jsonschema.Draft4Validator(schema)
    return sorted(
        f"{'/'.join(map(str, e.absolute_path)) or '<root>'}: {e.message}"
        for e in validator.iter_errors(instance)
    )
