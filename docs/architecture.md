# Architecture

Two pictures: where everything runs and how the pieces find each other, then the journey
of one model from a notebook to a promoted canary.

## Where everything runs

```mermaid
flowchart LR
    subgraph laptop["Laptop"]
        browser["Browser<br/>localhost:8080"]
        gcloud["infra/gcp-vm.sh tunnel<br/>(SSH -L 8080:10.64.140.43:80)"]
    end

    subgraph vm["GCP VM: e2-standard-8, 32 GB, Ubuntu 24.04"]
        subgraph k8s["Canonical Kubernetes 1.32 (Cilium, local-storage, L2 load balancer)"]
            subgraph ctl["namespace controller-*"]
                juju["Juju 3.6 controller"]
            end

            subgraph kf["namespace kubeflow: Juju model with ~40 applications"]
                gw["istio-ingressgateway<br/>LB 10.64.140.43"]
                auth["oidc-gatekeeper + dex-auth"]
                dash["kubeflow-dashboard<br/>jupyter-ui, kfp-ui, katib-ui"]
                kfp["kfp-api + argo-controller<br/>(kfp-db: mysql-k8s)"]
                katib["katib-controller<br/>(katib-db: mysql-k8s)"]
                kserve["kserve-controller<br/>+ knative-serving"]
                mlflow["mlflow-server 2.22<br/>(mlflow-mysql)"]
                minio[("mlflow-minio<br/>bucket mlflow")]
                rd["resource-dispatcher<br/>(Metacontroller)"]
                profiles["kubeflow-profiles"]
            end

            subgraph user["profile namespace (yours)"]
                nb["Notebook server<br/>notebooks/ckf-end-to-end.ipynb"]
                steps["Pipeline step pods<br/>prepare, train, evaluate,<br/>gate, register"]
                trials["Katib trial Jobs<br/>python -m ckf_e2e trial"]
                isvc["InferenceService credit-default<br/>revision v1 (90%) / v2 (10%)"]
                pd["PodDefaults, Secret,<br/>ServiceAccount kserve-controller-s3"]
            end
        end
        tf["Terraform: infra/terraform<br/>(kubeflow-mlflow module, track/1.11)"]
    end

    browser --> gcloud --> gw
    gw -- ext_authz --> auth
    gw --> dash
    tf -- juju provider --> juju --> kf
    profiles -- creates --> user
    mlflow -- "secrets, pod-defaults" --> rd
    minio -- "object-storage" --> kserve
    kserve -- "secrets, service-accounts" --> rd
    rd -- "copies into every profile" --> pd
    nb -- "KFP API (SA token)" --> kfp --> steps
    nb -- "Experiment" --> katib --> trials
    nb -- "InferenceService" --> kserve --> isvc
    steps -- "log + register" --> mlflow
    steps -- "model.pkl" --> minio
    isvc -- "storage-initializer pulls s3://mlflow/..." --> minio
```

**How credentials travel.** Nobody types a password into a pipeline or a manifest.
`mlflow-server` sends a Secret and two PodDefaults to `resource-dispatcher` over Juju
relations, and `kserve-controller` sends a Secret and the `kserve-controller-s3`
ServiceAccount, built from its `object-storage` relation with `mlflow-minio`.
`resource-dispatcher` copies all of them into every namespace labelled
`user.kubeflow.org/enabled`, which `kubeflow-profiles` puts on each profile namespace.
A pod opts in by label: the notebook through the boxes ticked under *Configurations*,
the pipeline's register step through `kubernetes.add_pod_label` in `pipeline.py`, and the
InferenceService through `serviceAccountName`.

**How you get in.** The ingress gateway's LoadBalancer IP exists only inside the VM, so the
laptop reaches it through an SSH tunnel. Logging in through `localhost` works because
`oidc-gatekeeper` sends the browser to the relative path `/dex/auth`.

## The journey of a model

```mermaid
sequenceDiagram
    autonumber
    actor You
    participant NB as Notebook
    participant KFP as Kubeflow Pipelines
    participant ML as MLflow + MinIO
    participant KT as Katib
    participant KS as KServe + Knative

    You->>NB: run the cells
    NB->>KFP: run pipeline.yaml (defaults)
    KFP->>KFP: prepare, train, evaluate, quality gate
    KFP->>ML: log run, register credit-default v1 (s3://mlflow/.../model)
    NB->>KT: apply katib/experiment.yaml
    KT->>KT: 12 TPE trials, 3 at a time, each prints roc_auc=...
    KT-->>NB: currentOptimalTrial: learning_rate, max_leaf_nodes
    NB->>KFP: run pipeline.yaml (best pair)
    KFP->>ML: register v2
    NB->>ML: compare v1 and v2 on the test set (decisions that flip)
    NB->>KS: apply kserve/isvc.yaml (storageUri = v1)
    KS->>ML: storage-initializer downloads v1
    NB->>KS: apply kserve/canary.yaml (storageUri = v2, canaryTrafficPercent 10)
    KS->>ML: storage-initializer downloads v2
    loop 200 requests with one probe row
        NB->>KS: POST /v1/models/credit-default:predict
        KS-->>NB: P(default) from v1 (about 90%) or v2 (about 10%)
    end
    NB->>KS: apply kserve/promote.yaml (no canaryTrafficPercent)
    KS-->>NB: every answer now comes from v2
```

## What talks to what, and over which port

| From | To | How |
|---|---|---|
| Browser | Kubeflow dashboard | `localhost:8080` → SSH tunnel → `10.64.140.43:80` (Istio gateway) |
| Notebook | KFP API | `ml-pipeline.kubeflow:8888`, service-account token from the *access-ml-pipeline* PodDefault |
| Notebook, register step | MLflow | `http://mlflow-server.kubeflow.svc.cluster.local:5000` (`MLFLOW_TRACKING_URI`) |
| Notebook, register step | MinIO | `http://mlflow-minio.kubeflow:9000` (`MLFLOW_S3_ENDPOINT_URL`), keys from the *access-minio* PodDefault |
| Storage initializer | MinIO | the endpoint and keys in the `kserve-controller-s3` Secret's annotations |
| Notebook (probe) | InferenceService | `status.address.url`, `http://credit-default.<namespace>.svc.cluster.local` |
| Katib's metrics collector | trial output | `/var/log/katib/metrics.log`, parsed for `name=value` |
