#!/usr/bin/env bash
# The MP2 VM on Google Cloud: 8 vCPUs, 32 GB, 200 GB disk, Ubuntu 24.04.
#
#   infra/gcp-vm.sh create     # create the VM (once)
#   infra/gcp-vm.sh ssh        # a shell on it
#   infra/gcp-vm.sh tunnel     # dashboard at http://localhost:8080 (keep it running)
#   infra/gcp-vm.sh stop       # stop paying for CPU and RAM (the disk is still billed)
#   infra/gcp-vm.sh start      # bring it back; Kubernetes and Kubeflow come back with it
#   infra/gcp-vm.sh status
#   infra/gcp-vm.sh delete     # everything gone, disk included
#
# e2-standard-8 is the largest machine a GCP free-trial account may run (8 vCPUs at once).
# Override with environment variables: PROJECT, ZONE, NAME, MACHINE, DISK_GB.
set -euo pipefail

PROJECT="${PROJECT:-$(gcloud config get-value project 2>/dev/null)}"
ZONE="${ZONE:-europe-west1-b}"
NAME="${NAME:-ckf}"
MACHINE="${MACHINE:-e2-standard-8}"
# 200 GB, not the tutorial's 50: the rawfile storage class reserves each volume's full size,
# and Kubeflow + MLflow claim about 124 GiB (three 3-unit MySQLs at 10 GiB each, two MinIOs,
# MLMD) on top of ~35 GB of images. With 100 GB the last volumes failed "Not enough disk space".
DISK_GB="${DISK_GB:-200}"
# The Istio ingress gateway's LoadBalancer IP, from infra/concierge.yaml.
GATEWAY_IP="${GATEWAY_IP:-10.64.140.43}"
LOCAL_PORT="${LOCAL_PORT:-8080}"

run() {
  printf '$ %s\n' "$*" >&2
  "$@"
}

need_project() {
  if [[ -z "$PROJECT" ]]; then
    echo "No GCP project: run 'gcloud auth login' and 'gcloud config set project <id>'," >&2
    echo "or set PROJECT=<id>." >&2
    exit 1
  fi
}

gc() {
  need_project
  run gcloud --project "$PROJECT" compute "$@"
}

case "${1:-}" in
  create)
    gc instances create "$NAME" \
      --zone "$ZONE" \
      --machine-type "$MACHINE" \
      --image-family ubuntu-2404-lts-amd64 \
      --image-project ubuntu-os-cloud \
      --boot-disk-size "${DISK_GB}GB" \
      --boot-disk-type pd-balanced \
      --labels purpose=ckf-end-to-end
    echo "Next: infra/gcp-vm.sh ssh, then follow docs/runbook.md section 2." >&2
    ;;
  ssh)
    shift
    gc ssh "$NAME" --zone "$ZONE" -- "$@"
    ;;
  tunnel)
    # Forward the gateway to localhost. Dex's login redirect is a relative path (/dex/auth,
    # set by oidc-gatekeeper), so logging in through localhost works without public-url.
    echo "Kubeflow dashboard: http://localhost:${LOCAL_PORT} (Ctrl-C to close)" >&2
    gc ssh "$NAME" --zone "$ZONE" -- -N -L "${LOCAL_PORT}:${GATEWAY_IP}:80"
    ;;
  start | stop)
    gc instances "$1" "$NAME" --zone "$ZONE"
    ;;
  status)
    gc instances describe "$NAME" --zone "$ZONE" \
      --format 'table(name,status,machineType.basename(),networkInterfaces[0].networkIP)'
    ;;
  delete)
    gc instances delete "$NAME" --zone "$ZONE"
    ;;
  *)
    sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
    ;;
esac
