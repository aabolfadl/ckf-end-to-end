"""notebooks/ckf-end-to-end.ipynb can't run outside Kubeflow, so check what can be checked."""

import ast
import importlib
import re
from pathlib import Path

import nbformat
import pytest

import ckf_e2e

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = nbformat.read(ROOT / "notebooks" / "ckf-end-to-end.ipynb", as_version=4)
CODE = [c.source for c in NOTEBOOK.cells if c.cell_type == "code"]
MODULES = ("cluster", "manifests", "probe", "registry")


def python_of(source: str) -> str:
    """Drop IPython magics, including their backslash-continued lines."""
    kept, in_magic = [], False
    for line in source.splitlines():
        if line.startswith("%") or in_magic:
            in_magic = line.rstrip().endswith("\\")
            continue
        kept.append(line)
    return "\n".join(kept)


def test_valid_and_stored_without_outputs():
    nbformat.validate(NOTEBOOK)
    assert all(not c.get("outputs") for c in NOTEBOOK.cells if c.cell_type == "code")


@pytest.mark.parametrize("index", range(len(CODE)))
def test_cells_parse(index):
    ast.parse(python_of(CODE[index]))


def test_every_ckf_e2e_call_exists():
    tree = ast.parse("\n".join(python_of(c) for c in CODE))
    used = {
        (node.value.id, node.attr)
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id in MODULES
    }
    assert used, "the notebook should use the package"
    for module, attr in sorted(used):
        assert hasattr(importlib.import_module(f"ckf_e2e.{module}"), attr), f"{module}.{attr}"


def test_files_it_reads_exist():
    text = "\n".join(CODE)
    assert (ROOT / "pipeline.yaml").exists() and '"pipeline.yaml"' in text
    assert (ROOT / "katib" / "experiment.yaml").exists()
    for template in re.findall(r'inference_service\("(\w+\.yaml)"', text):
        assert (ROOT / "kserve" / template).exists(), template


def test_installs_this_release():
    install = CODE[0]
    assert f"archive/refs/tags/v{ckf_e2e.__version__}.tar.gz" in install
    assert "kfp[kubernetes]==2.16.1" in install


def test_server_manifest_selects_the_three_poddefaults():
    import yaml

    server = yaml.safe_load((ROOT / "notebooks" / "server.yaml").read_text())
    labels = server["metadata"]["labels"]
    # access-ml-pipeline (kfp-profile-controller), mlflow-server-minio and access-minio
    # (mlflow-server's PodDefault selectors, mlflow-operator track/2.22 src/poddefaults/).
    for key in ("access-ml-pipeline", "mlflow-server-minio", "access-minio"):
        assert labels.get(key) == "true", key
