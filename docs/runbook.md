# Runbook

From an empty Google Cloud project to a credit-default model behind a 10% canary on
Charmed Kubeflow 1.11, then promoted. Budget about half a day the first time, most of it
waiting: 30 minutes for Kubeflow to settle, 15 for Katib.

`$NS` below is your profile namespace (you choose it at first login), and every command
says where it runs: **laptop**, **VM**, or **notebook** (a terminal or a cell in the
Kubeflow notebook server).

## 0. What you need

| | |
|---|---|
| Google Cloud | a project with billing (the free trial is enough) and `gcloud` on the laptop |
| VM | `e2-standard-8`: 8 vCPUs and 32 GB, with a 200 GB disk. Charmed Kubeflow's tutorial asks for 32 GB of RAM; the laptop's 16 GB is not enough |
| Time | the VM costs money only while it runs (the disk is billed either way): stop it between sessions |
| Versions | Charmed Kubeflow 1.11 (`track/1.11`, release 1.11-ubuntu2), MLflow 2.22, KServe 0.17, Katib 0.19, KFP 2.16, Juju 3.6, Canonical Kubernetes 1.32 |

Optional but useful first: `rehearsal/rehearse.sh all` on the laptop runs the same
pipeline, trial template, registry and KServe images with Docker (see the README).

## 1. Create the VM (laptop)

```bash
gcloud auth login
gcloud config set project <your-project-id>
git clone https://github.com/aabolfadl/ckf-end-to-end.git && cd ckf-end-to-end
infra/gcp-vm.sh create          # europe-west1-b by default; ZONE=... to change
infra/gcp-vm.sh ssh
```

## 2. Install Kubernetes, Juju and Charmed Kubeflow (VM)

```bash
git clone https://github.com/aabolfadl/ckf-end-to-end.git && cd ckf-end-to-end
infra/setup-vm.sh tools         # juju 3.6, concierge, terraform
infra/setup-vm.sh cluster       # concierge prepare: K8s 1.32 + a Juju controller on it
infra/setup-vm.sh cilium        # the two Cilium settings Istio needs
infra/setup-vm.sh sysctl        # inotify limits for one node running all of Kubeflow
read -rs TF_VAR_dex_password && export TF_VAR_dex_password   # 12+ characters
infra/setup-vm.sh kubeflow      # terraform apply: Kubeflow + MLflow, risk=stable
infra/setup-vm.sh wait          # until all applications are active
infra/setup-vm.sh check
```

While `wait` runs, open a second SSH session and watch it happen:

```bash
juju status -m kubeflow --watch 5s          # ~40 apps through blocked/waiting/error to active
kubectl get pods -n kubeflow -w
```

Applications go through `blocked`, `waiting` and even `error` while they configure each
other; that is normal for the first 15 to 30 minutes. `check` should print the gateway IP
`10.64.140.43`, `HTTP 302` from the dashboard (the redirect to Dex), `deployment-mode:
serverless` for KServe, and relations from `mlflow-server` and `kserve-controller` to
`resource-dispatcher`.

## 3. Log in and create your namespace (laptop)

```bash
infra/gcp-vm.sh tunnel          # keep it open
```

Open <http://localhost:8080>. Dex asks for an **Email Address**: type `admin` (the
`dex_username`), and the password you set. The first login asks you to name your namespace;
that is `$NS` from now on. On the VM, `kubectl get profiles` and `kubectl get ns $NS
--show-labels` show what the profile controller created: the namespace carries
`katib.kubeflow.org/metrics-collector-injection=enabled`,
`serving.kubeflow.org/inferenceservice=enabled` and `pipelines.kubeflow.org/enabled=true`.

Check that resource-dispatcher has already filled it (VM):

```bash
kubectl -n $NS get poddefaults
# access-ml-pipeline, mlflow-server-minio, mlflow-server-access-minio, ...
kubectl -n $NS get serviceaccount kserve-controller-s3
kubectl -n $NS get secret kserve-controller-s3 -o jsonpath='{.metadata.annotations}'
# serving.kserve.io/s3-endpoint: mlflow-minio.kubeflow:9000, s3-usehttps: "0", ...
```

## 4. A notebook server (browser)

**Notebooks > New notebook**: any name, the default JupyterLab image, 1 CPU, 4 GiB. Under
**Advanced options > Configurations** tick:

- *Allow access to Kubeflow Pipelines*
- *Allow access to MLFlow*
- *Allow access to Minio*

Each is a PodDefault; without them the notebook can't reach the KFP API, MLflow or the
model bucket. Launch, connect, open a terminal:

```bash
git clone --branch v0.1.0 https://github.com/aabolfadl/ckf-end-to-end.git
```

Open `ckf-end-to-end/notebooks/ckf-end-to-end.ipynb`, run the install cell, restart the
kernel, and run the rest one cell at a time. The sections below say what to look at while
each cell runs.

### Without the browser (VM)

The same profile and notebook server as manifests, and the notebook run end to end with
`nbconvert` inside the server's pod. This is how the first VM run was done.

```bash
kubectl apply -f infra/profile.yaml                 # profile "ahmed", owner "admin"
kubectl -n ahmed get poddefaults                    # filled by resource-dispatcher within seconds
kubectl -n ahmed apply -f notebooks/server.yaml     # the three Configurations as labels
kubectl -n ahmed exec -it ckf-e2e-0 -c ckf-e2e -- bash
```

Inside the pod, put conda first on the PATH. A `kubectl exec` shell doesn't get the
notebook's environment: `python3` there is the image's bare system Python 3.10 without pip,
while Jupyter and its kernels run `/opt/conda/bin/python` 3.11.

```bash
export PATH=/opt/conda/bin:$PATH
git clone --branch v0.1.0 https://github.com/aabolfadl/ckf-end-to-end.git && cd ckf-end-to-end/notebooks
pip install "kfp[kubernetes]==2.16.1" \
  "ckf-e2e[mlflow,probe,cluster] @ https://github.com/aabolfadl/ckf-end-to-end/archive/refs/tags/v0.1.0.tar.gz"
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
  --output ~/executed.ipynb ckf-end-to-end.ipynb
```

pip warns that this leaves `httpx` 0.23.0, older than JupyterLab 4.3 wants. The running server
and kernels are fine; it matters only if JupyterLab itself is restarted from that environment.

## 5. Version 1: the pipeline (notebook, cell "Version 1")

The cell submits `pipeline.yaml` with default hyperparameters and waits.

- **Pipelines > Runs > v1-defaults**: the graph has five steps; *prepare data* outputs
  two Datasets (24,000 and 6,000 rows, with their positive rate in the metadata), *evaluate*
  logs Metrics (ROC AUC about 0.777), *quality gate* passes at 0.75, *register in MLflow*
  outputs the version and its `s3://mlflow/...` URI. The run's outputs say the same.
- On the VM: `kubectl -n $NS get workflows` (Argo runs the pipeline) and
  `kubectl -n $NS get pods -w`. The register pod carries the labels
  `mlflow-server-minio=true` and `access-minio=true`; `kubectl -n $NS get pod <it> -o yaml`
  shows the MLflow variables the PodDefaults injected.
- **MLflow** (left menu): experiment *credit-default*, one run with params, `test_*`
  metrics and tags (`kfp_run_id`, `feature_order`), and **Models > credit-default**
  version 1.

## 6. Katib (notebook, cell "Katib")

The cell applies `katib/experiment.yaml` and waits for it to succeed (about 15 minutes:
12 trials, 3 at a time, and each trial's init container spends a minute or two in pip).

- **Experiments (AutoML) > credit-default-tune**: trials appear three at a time; the graph
  plots ROC AUC against the two hyperparameters.
- On the VM:

  ```bash
  kubectl -n $NS get experiment,suggestion,trial
  kubectl -n $NS get pods -l katib.kubeflow.org/experiment=credit-default-tune
  kubectl -n $NS logs <trial-pod> -c install                      # pip, into /deps
  kubectl -n $NS logs <trial-pod> -c training-container           # empty: output goes to the metrics file
  kubectl -n $NS logs <trial-pod> -c metrics-logger-and-collector # roc_auc=..., log_loss=...
  kubectl -n $NS get experiment credit-default-tune \
    -o jsonpath='{.status.currentOptimalTrial.parameterAssignments}'
  ```

  The trial pod has three containers: the `install` init container, the training container
  (its command rewritten by Katib's webhook into `sh -c "... 1>/var/log/katib/metrics.log
  2>&1"`), and the metrics collector sidecar Katib injected because the namespace has the
  `metrics-collector-injection` label. There is no `istio-proxy` container: the template
  turns sidecar injection off, or the Job would never complete.

## 7. Version 2 (notebook, cells "Version 2" and the comparison)

Same pipeline, with Katib's best pair. The comparison cell prints both versions' test-set
metrics and the decisions that would change at the 0.5 threshold (`flips`,
`newly_flagged`, `no_longer_flagged`): read it before letting version 2 take traffic. In
the local rehearsal, version 2 raised test ROC AUC only from 0.7774 to 0.7795, yet changed
the decision for 78 of the 6,000 test applicants (28 newly flagged, 50 no longer flagged).

## 8. Serve version 1 (notebook, cell "Serve version 1")

The cell renders `kserve/isvc.yaml` with version 1's storage URI, applies it, and waits
until the InferenceService is Ready with 100% on its revision; then it sends two rows.

```bash
kubectl -n $NS get inferenceservice credit-default
kubectl -n $NS get revisions                              # Knative: credit-default-predictor-00001
kubectl -n $NS get pods -l serving.kserve.io/inferenceservice=credit-default
kubectl -n $NS logs <predictor-pod> -c storage-initializer   # the s3://mlflow/... download
kubectl -n $NS logs <predictor-pod> -c kserve-container      # sklearnserver loading model.pkl
```

The answer looks like `{"predictions": [[0.83, 0.17], ...]}`: P(no default) and
P(default), because the manifest sets `PREDICT_PROBA=true`.

## 9. Version 2 as a 10% canary (notebook, cell "canary")

The cell applies `kserve/canary.yaml` (version 2's URI plus `canaryTrafficPercent: 10`),
waits for the new revision, prints the traffic table, and runs the probe: 200 requests
with the one row the two versions disagree on most.

```bash
kubectl -n $NS get revisions                    # 00001 and 00002, both Ready
kubectl -n $NS get inferenceservice credit-default \
  -o jsonpath='{range .status.components.predictor.traffic[*]}{.revisionName} {.percent}% {.tag}{"\n"}{end}'
# credit-default-predictor-00002 10% latest
# credit-default-predictor-00001 90% prev
kubectl -n $NS get inferenceservice credit-default -o jsonpath='{.status.components.predictor.address.url}'
```

The probe's report is the moment MP2 is about. This one is from the local rehearsal (400
requests, `rehearsal/rehearse.sh canary`); on the cluster the row and the counts will
differ, the shape won't:

```
probe row: P(default) is 0.571120 from version 1, 0.340802 from 2
400 requests: 362 answered by version 1, 38 by version 2, 0 by neither
share reaching version 2: 9.5% (95% interval 7.0% to 12.8%)
consistent with the expected 10%
```

Note what the probe row is: an applicant version 1 flags (0.57 is above the 0.5 threshold)
and version 2 doesn't. During the canary, that person's decision depends on which revision
happens to answer.

Tag routing (`serving.kserve.io/enable-tag-routing`) also gives the `latest` and `prev`
tags their own addresses (listed under `status.components.predictor`), to call one
version directly while the split is in place.

**Roll back** instead of promoting: apply the canary with `canaryTrafficPercent: 0`; the
latest revision stays deployed but gets no traffic.

## 10. Promote (notebook, cell "Promote")

`kserve/promote.yaml` is version 2 without `canaryTrafficPercent`. The revision takes 100%
and the probe sees only version 2. `kubectl -n $NS get revisions` still lists 00001 until
Knative garbage-collects it.

## 11. The same steps with kubectl only (VM)

Everything except submitting pipeline runs can be done from the VM. `render` needs MLflow
only to look up a version's storage URI:

```bash
sudo snap install astral-uv --classic
kubectl -n kubeflow port-forward svc/mlflow-server 5000:5000 >/dev/null &
export MLFLOW_TRACKING_URI=http://localhost:5000
ckf() { uvx --from "ckf-e2e[mlflow] @ https://github.com/aabolfadl/ckf-end-to-end/archive/refs/tags/v0.1.0.tar.gz" ckf-e2e "$@"; }

kubectl -n $NS apply -f katib/experiment.yaml
ckf render kserve/isvc.yaml    --version 1 | kubectl -n $NS apply -f -
ckf render kserve/canary.yaml  --version 2 | kubectl -n $NS apply -f -
ckf render kserve/promote.yaml --version 2 | kubectl -n $NS apply -f -
```

`kubectl apply` merges rather than replaces, which still removes `canaryTrafficPercent` on
promotion because the field was in the last applied configuration. If you created the
object from the notebook first, use `kubectl replace -f -` instead.

## 12. Stop, or tear down (laptop)

```bash
infra/gcp-vm.sh stop            # Kubernetes and Kubeflow come back with `start`
infra/gcp-vm.sh delete          # all of it, disk included
```

## Troubleshooting

| Symptom | Look at | Usual cause |
|---|---|---|
| Login page loops back to Dex | `juju status -m kubeflow oidc-gatekeeper dex-auth`; `kubectl -n kubeflow logs oidc-gatekeeper-0 -c oidc-authservice` | charms not active yet, or a wrong static password (`juju config dex-auth static-password`) |
| A notebook cell says `MISSING` for an MLflow or AWS variable | `kubectl -n $NS get poddefaults`; the notebook pod's labels | the box wasn't ticked, or resource-dispatcher hasn't synced (`juju status resource-dispatcher`) |
| A pipeline step fails in pip | the step's log in the Runs page | no egress to PyPI or GitHub from the cluster, or the `v0.1.0` tag missing |
| The register step can't reach MLflow | its pod's env (`kubectl get pod -o yaml`) | the pod labels didn't match the PodDefaults: check `pipeline.yaml`'s `platforms` section |
| Katib trials stay *Running* forever | `kubectl -n $NS get pod <trial> -o jsonpath='{.spec.containers[*].name}'` | an `istio-proxy` container kept the Job alive: the template's `sidecar.istio.io/inject: "false"` is missing |
| Trials succeed but the experiment has no metrics | `-c metrics-logger-and-collector` logs | the trial printed nothing matching `name=value`, or the namespace lacks the collector-injection label |
| InferenceService never Ready | `-c storage-initializer` logs; `kubectl -n $NS describe isvc credit-default` | 403 from MinIO (the `kserve-controller-s3` Secret points at the wrong MinIO: check the `mlflow-minio:object-storage` relation), or a `models:/` URI instead of `s3://` |
| `canaryTrafficPercent` is ignored | `juju config -m kubeflow kserve-controller deployment-mode` | the controller runs in Standard (raw) mode; canaries need Knative mode |
| The probe sees answers from *neither* version | the probe row's expected values | the notebook's scikit-learn differs from the pipeline's: reinstall and restart the kernel |

## Where this departs from the official instructions, and why

- **Terraform module.** The Get started tutorial applies `modules/kubeflow`; this uses
  `modules/kubeflow-mlflow` on the same track, which adds MLflow, resource-dispatcher and
  the MLflow-KServe wiring in one step. The Charmed MLflow tutorial for connecting to
  Kubeflow still describes a 1.10 bundle and `juju integrate` commands by hand.
- **`risk = "stable"`.** The tutorial runs `terraform apply -auto-approve` with no
  variables and says it deploys the latest supported version, but on `track/1.11` the
  module's `risk` variable defaults to `edge`.
- **Cilium.** CKF's own CI patches Cilium for Istio on Canonical Kubernetes; the tutorial
  doesn't mention it. `setup-vm.sh cilium` applies the same two settings.
- **A 200 GB disk, not 50.** The `csi-rawfile-default` storage class reserves every
  volume's full size. Kubeflow + MLflow claim about 124 GiB (three MySQL applications with
  three 10 GiB units each, two MinIOs, MLMD), and the images take another ~35 GB. With a
  100 GB disk the last five volumes failed with `ResourceExhausted: Not enough disk space`
  and Terraform waited on them; growing the disk online (`gcloud compute disks resize`,
  `growpart`, `resize2fs`) unblocked them.
- **inotify limits.** With the Ubuntu default of 128 inotify instances the node ran out
  (`Too many open files`). `setup-vm.sh sysctl` raises them to the values CKF's own CI
  sets on its nodes.
- **No LXD or charmcraft** in `concierge.yaml`: nothing here builds charms.
- **No `agent-version: 3.6.14`.** The tutorial's `concierge.yaml` pins the controller agent
  to 3.6.14 while installing the client from `3.6/stable`. On 2 Dec 2026 that client was
  3.6.29, and the skewed bootstrap on Kubernetes failed: the controller pod's `mongodb`
  container crash-looped on `cannot read certificate authority file: /var/lib/juju/ca.crt`,
  and `juju bootstrap` gave up after 60 attempts (concierge retried once, with the same
  result). Without the pin the agent matches the client and the bootstrap takes a minute.
