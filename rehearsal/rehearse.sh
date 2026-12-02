#!/usr/bin/env bash
# Rehearse the whole flow on one machine with Docker, before (or without) the cloud VM.
#
#   rehearsal/rehearse.sh all        # every stage below, in order (about 25 minutes)
#   rehearsal/rehearse.sh up         # MinIO and MLflow 2.22, both the rocks CKF deploys
#   rehearsal/rehearse.sh v1         # the pipeline with defaults -> model version 1
#   rehearsal/rehearse.sh tune       # Katib's trial pod in Docker -> best hyperparameters
#   rehearsal/rehearse.sh v2         # the pipeline with the best pair -> model version 2
#   rehearsal/rehearse.sh serve      # storage-initializer + sklearnserver rocks, one per version
#   rehearsal/rehearse.sh canary     # a 90/10 split in front; the probe must see about 10%
#   rehearsal/rehearse.sh promote    # 100% to version 2; the probe must see only version 2
#   rehearsal/rehearse.sh down       # remove containers, volumes and state
#
# What is real here: the pipeline's components and their pip installs (kfp.local), the
# MLflow server configured the way the charm configures it, artifacts in MinIO under
# s3://mlflow, Katib's trial template, and the
# exact KServe 0.17 rocks Charmed Kubeflow 1.11 deploys: the storage initializer downloads
# s3://mlflow/... and sklearnserver serves it with PREDICT_PROBA=true.
# What stands in: kfp.local for the KFP backend, random draws for Katib's TPE, and nginx's
# split_clients for Knative's traffic split, SQLite for MySQL. Istio, Dex and the profiles
# aren't involved.
#
# Needs Docker and `uv sync --extra mlflow --extra probe` in the repository.
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
STATE="$REPO/.rehearsal"
PY="$REPO/.venv/bin/python"
NET=ckf-e2e

# The images Charmed Kubeflow 1.11 deploys: minio charm 1.10 (mlflow-minio), mlflow-server
# 2.22 (metadata.yaml), and kserve-controller on track/0.17 (src/default-custom-images.json).
MLFLOW_IMAGE=docker.io/charmedkubeflow/mlflow:2.22.0-5be7a7a-20260901030551
MINIO_IMAGE=docker.io/charmedkubeflow/minio:ckf-1.10-25a3ea0
STORAGE_INITIALIZER_IMAGE=docker.io/charmedkubeflow/storage-initializer:0.17.0-9379e1b-20260825092926
SKLEARNSERVER_IMAGE=docker.io/charmedkubeflow/sklearnserver:0.17.0-9946fc8-20261110145026
SPLIT_IMAGE=docker.io/library/nginx:1.31.10-alpine
HELPER_IMAGE=docker.io/library/python:3.11-slim

MINIO_PORT=19000
MLFLOW_PORT=15000
SPLIT_PORT=18090
MODEL=credit-default

export AWS_ACCESS_KEY_ID=rehearsal
export AWS_SECRET_ACCESS_KEY=rehearsal-secret-key
export MLFLOW_TRACKING_URI="http://127.0.0.1:${MLFLOW_PORT}"
export MLFLOW_S3_ENDPOINT_URL="http://127.0.0.1:${MINIO_PORT}"

run() {
  printf '$ %s\n' "$*" >&2
  "$@"
}

say() { printf '\n== %s\n' "$*" >&2; }

wait_for() { # url, what
  for _ in $(seq 1 90); do
    if curl -fsS -o /dev/null "$1" 2>/dev/null; then return 0; fi
    sleep 2
  done
  echo "timed out waiting for $2 at $1" >&2
  return 1
}

field() { # json-file, key
  "$PY" -c 'import json, sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$1" "$2"
}

stage_up() {
  say "MinIO and MLflow, the rocks behind mlflow-minio and mlflow-server"
  mkdir -p "$STATE"
  docker network inspect "$NET" >/dev/null 2>&1 || run docker network create "$NET" >/dev/null
  run docker run -d --name ckf-e2e-minio --network "$NET" -p "127.0.0.1:${MINIO_PORT}:9000" \
    -e MINIO_ROOT_USER="$AWS_ACCESS_KEY_ID" -e MINIO_ROOT_PASSWORD="$AWS_SECRET_ACCESS_KEY" \
    "$MINIO_IMAGE" server /data >/dev/null
  wait_for "http://127.0.0.1:${MINIO_PORT}/minio/health/live" MinIO
  run "$PY" -c 'import boto3, os; boto3.client("s3", endpoint_url=os.environ["MLFLOW_S3_ENDPOINT_URL"]).create_bucket(Bucket="mlflow")'
  # Configured the way the charm configures it: `mlflow server` with every option given as an
  # environment variable (mlflow-operator track/2.22, _get_mlflow_serve_env_vars). Artifacts
  # go to s3://mlflow and the clients write them there themselves (no artifact proxying).
  run docker run -d --name ckf-e2e-mlflow --network "$NET" -p "127.0.0.1:${MLFLOW_PORT}:5000" \
    -e AWS_ACCESS_KEY_ID -e AWS_SECRET_ACCESS_KEY \
    -e MLFLOW_BACKEND_STORE_URI=sqlite:////tmp/mlflow.db \
    -e MLFLOW_DEFAULT_ARTIFACT_ROOT=s3://mlflow \
    -e MLFLOW_S3_ENDPOINT_URL=http://ckf-e2e-minio:9000 \
    -e MLFLOW_SERVE_ARTIFACTS=False -e MLFLOW_HOST=0.0.0.0 -e MLFLOW_PORT=5000 \
    --entrypoint mlflow "$MLFLOW_IMAGE" server >/dev/null
  wait_for "${MLFLOW_TRACKING_URI}/health" MLflow
}

stage_v1() {
  say "Pipeline, version 1 (default hyperparameters)"
  run "$PY" "$REPO/rehearsal/run_pipeline.py" v1 --out "$STATE/v1.json"
}

stage_tune() {
  say "Katib's trial pod, six trials"
  run "$PY" "$REPO/rehearsal/katib_trials.py" --trials 6 --out "$STATE/best.json"
}

stage_v2() {
  say "Pipeline, version 2 (the best trial's hyperparameters)"
  run "$PY" "$REPO/rehearsal/run_pipeline.py" v2 --best "$STATE/best.json" --out "$STATE/v2.json"
  run "$PY" -m ckf_e2e compare --old "$(field "$STATE/v1.json" version)" \
    --new "$(field "$STATE/v2.json" version)"
}

serve_version() { # v1 | v2
  local v=$1 uri volume
  uri=$(field "$STATE/$v.json" storage_uri)
  volume="ckf-e2e-model-$v"
  run docker volume create "$volume" >/dev/null
  # An emptyDir is writable by any user; a Docker volume isn't, and the rocks don't run as root.
  run docker run --rm -v "$volume:/mnt/models" "$HELPER_IMAGE" chmod 0777 /mnt/models
  # What KServe's storage-initializer init container does, with the env vars the KServe
  # webhook derives from the kserve-controller-s3 secret's annotations.
  run docker run --rm --network "$NET" -v "$volume:/mnt/models" \
    -e AWS_ACCESS_KEY_ID -e AWS_SECRET_ACCESS_KEY \
    -e AWS_ENDPOINT_URL=http://ckf-e2e-minio:9000 -e S3_USE_HTTPS=0 -e S3_VERIFY_SSL=0 \
    -e AWS_DEFAULT_REGION=us-east-1 \
    "$STORAGE_INITIALIZER_IMAGE" "$uri" /mnt/models
  # What the kserve-sklearnserver ServingRuntime runs, with the InferenceService's env.
  run docker run -d --name "ckf-e2e-$v" --network "$NET" -v "$volume:/mnt/models:ro" \
    --cpus 1 --memory 1g -e PREDICT_PROBA=true \
    "$SKLEARNSERVER_IMAGE" --model_name="$MODEL" --model_dir=/mnt/models --http_port=8080 >/dev/null
}

write_split() { # percent of traffic for v2
  {
    echo "events {}"
    echo "http {"
    echo "  access_log off;"
    echo "  # Stand-in for Knative's revision split: a random share of requests to v2."
    echo "  split_clients \"\${request_id}\" \$backend {"
    # nginx accepts neither 0% nor a 100% entry next to "*", so the ends are written as "*".
    if [[ $1 -eq 0 ]]; then
      echo "    * v1;"
    elif [[ $1 -ge 100 ]]; then
      echo "    * v2;"
    else
      echo "    $1% v2;"
      echo "    * v1;"
    fi
    echo "  }"
    echo "  upstream v1 { server ckf-e2e-v1:8080; }"
    echo "  upstream v2 { server ckf-e2e-v2:8080; }"
    echo "  server { listen 80; location / { proxy_pass http://\$backend; } }"
    echo "}"
  } >"$STATE/nginx.conf"
}

stage_serve() {
  say "Serve both versions with the KServe 0.17 rocks"
  # Start from scratch, so the stage can be rerun on its own.
  docker rm -f ckf-e2e-split ckf-e2e-v1 ckf-e2e-v2 >/dev/null 2>&1 || true
  docker volume rm -f ckf-e2e-model-v1 ckf-e2e-model-v2 >/dev/null 2>&1 || true
  serve_version v1
  serve_version v2
  write_split 0
  run docker run -d --name ckf-e2e-split --network "$NET" -p "127.0.0.1:${SPLIT_PORT}:80" \
    -v "$STATE/nginx.conf:/etc/nginx/nginx.conf:ro" "$SPLIT_IMAGE" >/dev/null
  wait_for "http://127.0.0.1:${SPLIT_PORT}/v1/models/${MODEL}" "sklearnserver (version 1)"
  run curl -fsS -H 'Content-Type: application/json' \
    -d '{"instances": [[20000, 2, 2, 1, 24, 2, 2, -1, -1, -2, -2, 3913, 3102, 689, 0, 0, 0, 0, 689, 0, 0, 0, 0]]}' \
    "http://127.0.0.1:${SPLIT_PORT}/v1/models/${MODEL}:predict"
  echo >&2
}

probe() { # expected share for v2, requests
  run "$PY" -m ckf_e2e probe --url "http://127.0.0.1:${SPLIT_PORT}" \
    --old "$(field "$STATE/v1.json" version)" --new "$(field "$STATE/v2.json" version)" \
    -n "$2" --expect "$1"
}

reload_split() {
  write_split "$1"
  run docker exec ckf-e2e-split nginx -s reload
  sleep 1
}

stage_canary() {
  say "Canary: 10% of requests to version 2"
  reload_split 10
  probe 0.10 400
}

stage_promote() {
  say "Promote: all requests to version 2"
  reload_split 100
  probe 1.0 100
}

stage_down() {
  say "Tear down"
  for c in ckf-e2e-split ckf-e2e-v1 ckf-e2e-v2 ckf-e2e-mlflow ckf-e2e-minio; do
    docker rm -f "$c" >/dev/null 2>&1 || true
  done
  for v in ckf-e2e-model-v1 ckf-e2e-model-v2; do
    docker volume rm -f "$v" >/dev/null 2>&1 || true
  done
  docker network rm "$NET" >/dev/null 2>&1 || true
  rm -rf "$STATE"
}

case "${1:-}" in
  up | v1 | tune | v2 | serve | canary | promote | down) "stage_$1" ;;
  all)
    for s in up v1 tune v2 serve canary promote; do "stage_$s"; done
    say "Rehearsal passed. Clean up with: rehearsal/rehearse.sh down"
    ;;
  *)
    sed -n '2,21p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
    ;;
esac
