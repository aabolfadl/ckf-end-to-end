"""Run pipeline.py locally with kfp.local, the way the cluster would run each step.

Every step gets a fresh virtualenv and runs the component's own install command (pip install
of this checkout instead of the release tag), so the rehearsal exercises the same
``packages_to_install`` lines as the cluster. MLflow, MinIO and the credentials come from
the environment, as the PodDefaults provide them on Charmed Kubeflow.

    python rehearsal/run_pipeline.py v1 --out .rehearsal/v1.json
    python rehearsal/run_pipeline.py v2 --best .rehearsal/best.json --out .rehearsal/v2.json
"""

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("name", help="a label for the run, e.g. v1")
    parser.add_argument("--best", type=Path, help="JSON from katib_trials.py")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    for var in ("MLFLOW_TRACKING_URI", "MLFLOW_S3_ENDPOINT_URL", "AWS_ACCESS_KEY_ID"):
        if not os.environ.get(var):
            raise SystemExit(f"{var} is not set; run this through rehearsal/rehearse.sh")

    # Must be set before pipeline.py is imported: it decides what each step pip-installs.
    os.environ.setdefault("CKF_E2E_PACKAGE", str(ROOT))
    sys.path.insert(0, str(ROOT))
    from kfp import local

    import pipeline

    arguments = {}
    if args.best:
        best = json.loads(args.best.read_text())["parameters"]
        arguments = {
            "learning_rate": float(best["learning_rate"]),
            "max_leaf_nodes": int(best["max_leaf_nodes"]),
        }
    work = args.out.parent / "kfp"
    work.mkdir(parents=True, exist_ok=True)
    os.chdir(work)
    local.init(runner=local.SubprocessRunner(use_venv=True), pipeline_root=str(work / "outputs"))
    print(f"{args.name}: running the pipeline with {arguments or 'its defaults'}", flush=True)
    task = pipeline.credit_default(**arguments)
    result = {
        "name": args.name,
        "arguments": arguments,
        "version": task.outputs["version"],
        "storage_uri": task.outputs["storage_uri"],
    }
    args.out.write_text(json.dumps(result, indent=2))
    print(f"{args.name}: registered version {result['version']} at {result['storage_uri']}")


if __name__ == "__main__":
    main()
