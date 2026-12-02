output "model" {
  description = "The Juju model everything was deployed into."
  value       = module.kubeflow_mlflow.model
}
