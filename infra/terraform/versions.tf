terraform {
  required_version = ">= 1.6"

  required_providers {
    # Same constraint as modules/kubeflow on track/1.11.
    juju = {
      source  = "juju/juju"
      version = ">= 0.14.0, < 1.0.0"
    }
  }
}

# No settings: the provider uses the controller the local juju client is logged in to.
provider "juju" {}
