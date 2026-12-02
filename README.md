# ckf-end-to-end

Charmed Kubeflow used the way a customer would use it: from a notebook to a model serving
traffic behind a 10% canary, then promoted.

One credit-default model goes through every part of the platform:

1. **Kubeflow Pipelines v2** trains it, evaluates it, gates it on test ROC AUC and
   registers it in **MLflow** (`pipeline.py`).
2. **Katib** tunes the training step's two hyperparameters (`katib/experiment.yaml`).
3. The pipeline runs again with the best pair, giving version 2.
4. **KServe** serves version 1, then version 2 as a 10% canary (`kserve/`), and a probe
   shows which version answered each request. Then version 2 is promoted.

All of it on Charmed Kubeflow 1.11 with MLflow 2.22, deployed by Terraform on a 32 GB VM,
logged into through **Dex**, with **Istio** in front.

```mermaid
flowchart LR
    nb["Notebook"] -->|run pipeline.yaml| kfp["KFP v2<br/>prepare, train, evaluate,<br/>gate, register"]
    kfp -->|v1, v2| mlflow[("MLflow 2.22<br/>+ MinIO s3://mlflow")]
    nb -->|katib/experiment.yaml| katib["Katib<br/>12 TPE trials"]
    katib -->|best learning_rate,<br/>max_leaf_nodes| nb
    nb -->|kserve/*.yaml| kserve["KServe + Knative<br/>v1 90% / v2 10%"]
    kserve -->|storage-initializer| mlflow
    nb -->|probe: 200 requests| kserve
```

More in [docs/architecture.md](docs/architecture.md); the step-by-step operation is in
[docs/runbook.md](docs/runbook.md).

## What has been checked, and where

| Check | Where | Result |
|---|---|---|
| Unit and manifest tests (75): data, model, Katib output format, MLflow registration, the compiled pipeline, the Katib Experiment and InferenceServices against their published schemas, the notebook | laptop and CI | pass |
| The pipeline, each step in its own virtualenv with its real `pip install` line (kfp.local) | laptop | pass |
| The whole flow with the images Charmed Kubeflow 1.11 deploys: MLflow and MinIO rocks, Katib's trial template, KServe's storage-initializer and sklearnserver rocks, a 90/10 split ([rehearsal/](rehearsal/)) | laptop, Docker | pass, 2 Dec 2026: on the canary 40 of 400 requests reached version 2 (10.0%, 95% interval 7.4% to 13.3%); after promotion 100 of 100 |
| The Terraform root module (`init`, `validate`) against the pinned `track/1.11` solution | laptop and CI | pass |
| The whole flow on Charmed Kubeflow 1.11, run by the notebook ([run record](docs/runs/2026-12-02-ckf-1.11.md)) | GCP VM | pass, 2 Dec 2026: 20 of 200 canary requests reached version 2 (10.0%, 95% interval 6.6% to 14.9%); after promotion 50 of 50 |

The first run on Charmed Kubeflow found five problems the local rehearsal couldn't: a Juju
agent pin that breaks bootstrap, a disk too small for the volumes Kubeflow claims, inotify
limits, a `juju wait-for` that stopped seeing updates, and Metrics metadata that differs
between the KFP backend and `kfp.local`. Each is fixed in the repository, and the
[run record](docs/runs/2026-12-02-ckf-1.11.md) lists them with what changed.

## Layout

| Path | What it is |
|---|---|
| [`pipeline.py`](pipeline.py), [`pipeline.yaml`](pipeline.yaml) | The KFP v2 pipeline and its compiled form (`python pipeline.py`) |
| [`katib/experiment.yaml`](katib/experiment.yaml) | The Katib Experiment: TPE over `learning_rate` (log-uniform) and `max_leaf_nodes` |
| [`kserve/`](kserve/) | InferenceServices for version 1, the 10% canary, and the promotion |
| [`notebooks/ckf-end-to-end.ipynb`](notebooks/ckf-end-to-end.ipynb) | The whole flow, run from a Kubeflow notebook server |
| [`src/ckf_e2e/`](src/ckf_e2e/) | The code all of the above runs: data, model, Katib trial, MLflow registry, manifest rendering, cluster helpers, the canary probe |
| [`infra/`](infra/) | The GCP VM (`gcp-vm.sh`), its setup (`setup-vm.sh`, `concierge.yaml`), and Terraform for Charmed Kubeflow + MLflow |
| [`rehearsal/`](rehearsal/) | The same flow on one machine with Docker and CKF's own images |
| [`docs/`](docs/) | Architecture, runbook |
| [`tests/`](tests/) | Tests, and the vendored Katib and InferenceService schemas they validate against |

## Quick start

Locally, with Docker and [uv](https://docs.astral.sh/uv/):

```bash
uv sync --extra mlflow --extra probe --extra cluster
uv run pytest -q
rehearsal/rehearse.sh all      # 10 to 25 minutes, mostly pip inside the steps and trials
rehearsal/rehearse.sh down
```

On Charmed Kubeflow: follow [docs/runbook.md](docs/runbook.md), from `infra/gcp-vm.sh
create` to the probe's report.

## Versions

Everything is pinned to what Charmed Kubeflow 1.11 (release 1.11-ubuntu2) deploys.

| Component | Version | Pinned where |
|---|---|---|
| Charmed Kubeflow | 1.11, `charmed-kubeflow-solutions` at `157e3b0` | `infra/terraform/main.tf` |
| Kubernetes, Juju | Canonical K8s 1.32-classic, Juju 3.6/stable (client and agent 3.6.29 on 2 Dec 2026) | `infra/concierge.yaml` |
| MLflow | server 2.22 (rock `2.22.0-5be7a7a`), client 2.22.4 | `pyproject.toml` |
| KFP | backend 2.16, SDK `kfp[kubernetes]==2.16.1` | `pyproject.toml`, notebook |
| Katib | 0.19 | `katib/experiment.yaml`, its schema in `tests/schemas/` |
| KServe | 0.17, sklearnserver rock `0.17.0-9946fc8-20261110145026` | `kserve/`, `rehearsal/rehearse.sh` |
| scikit-learn, numpy, scipy, pandas | 1.5.2, 2.2.4, 1.15.2, 2.2.3: what that sklearnserver image runs | `pyproject.toml` |
| Python | 3.11, the sklearnserver image's | every component's `python:3.11-slim` |

## Decisions worth explaining

- **Train with exactly what serves.** The sklearn server in KServe 0.17 locks scikit-learn
  1.5.2. A pickle from a newer scikit-learn may not load there, or may load and behave
  differently, so the package pins the server's versions rather than the latest ones.
- **One package, two callers.** Pipeline components and Katib trials both pip-install
  this repository at a release tag, so Katib tunes the pipeline's own training code, not a
  copy of it.
- **Credentials by label, never by value.** Only the register step talks to MLflow, and it
  gets the tracking URI and MinIO keys from the PodDefaults that `mlflow-server` sends to
  every profile namespace, selected by two pod labels. No secret ends up in the pipeline
  spec.
- **A failing gate task, not `dsl.If`.** Either works on the backend, but `kfp.local`
  2.16.1 can't evaluate a condition on an upstream task's output: it ran both branches of
  an If/Else, and a lone If skipped registration while reporting success. A task that fails
  behaves the same everywhere.
- **The Kubernetes client, not the Katib SDK.** `kubeflow-katib` 0.19 needs protobuf<5 and
  `kfp` 2.16 needs protobuf 6, so the notebook applies the repository's YAML through the
  plain Kubernetes client instead. The same YAML is what `kubectl` applies in the runbook.
- **A plain pickle and a real S3 URI.** MLflow logs the model with
  `serialization_format="pickle"` (the server loads the one `*.pkl` it finds with
  `joblib.load`), and manifests get the version's `s3://mlflow/...` location, since KServe
  can't resolve `models:/`.
- **Watch decisions, not just status codes.** The server returns probabilities
  (`PREDICT_PROBA=true`), so the probe can tell from each answer which version produced
  it, and `compare` reports how many test-set decisions version 2 would change before it
  takes any traffic.

## Data

`credit-default` is "Default of Credit Card Clients" (Yeh, 2009; UCI Machine Learning
Repository, <https://doi.org/10.24432/C55S3H>), CC BY 4.0, in TabArena's curation on
OpenML (data id 46919). It ships inside the package; see
[`src/ckf_e2e/datasets/NOTICE.md`](src/ckf_e2e/datasets/NOTICE.md) for the changes made.

## Licence

Apache 2.0.
