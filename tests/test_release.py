"""Every place that names the release agrees, so the tag URLs the cluster installs from exist."""

import re
from pathlib import Path

import pytest

import ckf_e2e

ROOT = Path(__file__).resolve().parents[1]
TAG_URL = re.compile(r"ckf-end-to-end/archive/refs/tags/v([0-9.]+)\.tar\.gz")
CLONE = re.compile(r"git clone --branch v([0-9.]+) https://github.com/aabolfadl/ckf-end-to-end")


def test_package_version_matches_pyproject():
    tomllib = pytest.importorskip("tomllib")  # Python 3.11+
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert pyproject["project"]["version"] == ckf_e2e.__version__


def test_every_tag_reference_is_this_release():
    files = [
        "pipeline.yaml",
        "katib/experiment.yaml",
        "notebooks/ckf-end-to-end.ipynb",
        "docs/runbook.md",
    ]
    found = []
    for name in files:
        text = (ROOT / name).read_text()
        found += [(name, v) for v in TAG_URL.findall(text) + CLONE.findall(text)]
    assert found, "expected release references"
    assert {v for _, v in found} == {ckf_e2e.__version__}, found
