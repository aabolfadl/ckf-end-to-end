#!/usr/bin/env bash
# Install Charmed Kubeflow 1.11 + MLflow 2.22 on the MP2 VM. Run it ON the VM, from a clone
# of this repository, one stage at a time:
#
#   infra/setup-vm.sh tools        # snaps: juju 3.6, concierge, terraform (and kubectl via concierge)
#   infra/setup-vm.sh cluster      # sudo concierge prepare: Canonical K8s 1.32 + Juju controller
#   infra/setup-vm.sh cilium       # the two Cilium settings Istio needs (as CKF's CI does)
#   infra/setup-vm.sh sysctl       # inotify limits a single-node Kubeflow needs (as CKF's CI does)
#   infra/setup-vm.sh kubeflow     # terraform apply of infra/terraform (needs TF_VAR_dex_password)
#   infra/setup-vm.sh wait         # until every application is active (15 to 30 minutes)
#   infra/setup-vm.sh check        # the gateway IP, dashboard reachability, MLflow wiring
#
# Every command is echoed with a '$ ' prefix before it runs. The commands are those of the
# Charmed Kubeflow 1.11 "Get started" tutorial, except that Terraform deploys the
# kubeflow-mlflow solution module (with risk=stable) instead of modules/kubeflow.
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
GATEWAY_IP=10.64.140.43
WAIT_SECS="${WAIT_SECS:-3600}"

run() {
  printf '$ %s\n' "$*" >&2
  "$@"
}

stage_tools() {
  run sudo snap install juju --channel 3.6/stable --classic
  run sudo snap install concierge --classic
  run sudo snap install terraform --channel latest/stable --classic
  run sudo apt-get install -yqq git jq
}

stage_cluster() {
  run sudo concierge prepare --trace -c "$REPO/infra/concierge.yaml"
  run juju status -m controller
  run kubectl get nodes -o wide
}

stage_cilium() {
  # https://docs.cilium.io/en/stable/network/servicemesh/istio/ and
  # charmed-kubeflow-solutions .github/workflows/deploy-to-k8s.yaml: without these, Istio's
  # sidecars and Cilium's socket load balancing fight over service traffic.
  run kubectl -n kube-system patch configmap cilium-config --type merge \
    --patch '{"data":{"bpf-lb-sock-hostns-only":"true","cni-exclusive":"false"}}'
  run kubectl -n kube-system rollout restart daemonset cilium
  run kubectl -n kube-system rollout status daemonset cilium --timeout 10m
}

stage_sysctl() {
  # Ubuntu allows 128 inotify instances per user; a single node running all of Kubeflow
  # exhausts them ("Too many open files"). Same values as charmed-kubeflow-solutions
  # scripts/gh-actions/set_eks_sysctl_config.sh, persisted across reboots.
  printf '%s\n' "fs.inotify.max_user_instances = 1280" "fs.inotify.max_user_watches = 655360" |
    run sudo tee /etc/sysctl.d/99-kubeflow.conf >/dev/null
  run sudo sysctl --system >/dev/null
  run sysctl fs.inotify.max_user_instances fs.inotify.max_user_watches
}

stage_kubeflow() {
  if [[ -z "${TF_VAR_dex_password:-}" ]]; then
    echo "Set the dashboard password first:  read -rs TF_VAR_dex_password && export TF_VAR_dex_password" >&2
    exit 1
  fi
  cd "$REPO/infra/terraform"
  run terraform init -input=false
  run terraform apply -input=false -auto-approve
}

stage_wait() {
  # Charms pass through blocked, waiting and even error while they configure each other;
  # that is normal until everything settles. This polls `juju status` rather than using
  # `juju wait-for`: on the first VM run wait-for went on printing "waiting..." for 24
  # minutes after all 41 applications were active (the same query, run fresh, returned at
  # once), presumably because its watch dropped while the controller was overloaded.
  local deadline=$((SECONDS + WAIT_SECS)) summary
  while :; do
    summary=$(juju status -m kubeflow --format=json |
      jq -r '[.applications[]."application-status".current] | group_by(.) | map("\(.[0])=\(length)") | join(" ")')
    echo "$(date +%T) ${summary}"
    [[ $summary =~ ^active=[0-9]+$ ]] && break
    if ((SECONDS > deadline)); then
      echo "timed out after ${WAIT_SECS}s" >&2
      return 1
    fi
    sleep 30
  done
  run juju status -m kubeflow
}

stage_check() {
  local ip
  ip=$(kubectl -n kubeflow get svc istio-ingressgateway-workload \
    -o jsonpath='{.status.loadBalancer.ingress[0].ip}')
  echo "gateway LoadBalancer IP: ${ip:-<none>} (expected ${GATEWAY_IP})"
  run curl -s -o /dev/null -w 'dashboard: HTTP %{http_code} (302 to the Dex login is right)\n' \
    "http://${ip:-$GATEWAY_IP}/"
  run juju config -m kubeflow kserve-controller deployment-mode
  run juju status -m kubeflow --relations mlflow-server resource-dispatcher kserve-controller
}

case "${1:-}" in
  tools | cluster | cilium | sysctl | kubeflow | wait | check) "stage_$1" ;;
  *)
    sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
    ;;
esac
