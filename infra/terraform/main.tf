# Charmed Kubeflow 1.11 with MLflow 2.22, deployed by Canonical's own solution module.
#
# This root module only pins things down. modules/kubeflow-mlflow on track/1.11 deploys the
# 37 Kubeflow applications (modules/kubeflow) plus mlflow-server, mlflow-minio, mlflow-mysql
# and resource-dispatcher, and integrates them so that:
#   - notebooks and pipeline steps get MLflow's URI and MinIO keys through PodDefaults;
#   - kserve-controller's S3 credentials point at mlflow-minio (mlflow_kserve_integration),
#     so an InferenceService can download a model straight from MLflow's bucket.
#
# The source is pinned to the commit tagged "Release 1.11-ubuntu2" (10 September 2026) rather
# than the moving track/1.11 branch. Each charm module inside it still follows its channel.

module "kubeflow_mlflow" {
  source = "git::https://github.com/canonical/charmed-kubeflow-solutions//modules/kubeflow-mlflow?ref=157e3b0582bef96b9d31a89c371f5c2f35f3b393"

  # The module defaults to edge (track/1.11 variables.tf). Ask for what the docs promise.
  risk = "stable"

  dex_static_username = var.dex_username
  dex_static_password = var.dex_password
}
