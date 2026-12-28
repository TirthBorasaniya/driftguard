#!/usr/bin/env bash
# Create the kind cluster and install Strimzi, KEDA, kube-prometheus-stack, and DriftGuard.
# Refuses to start while the Compose stack or another kind cluster is running.
set -euo pipefail

CLUSTER=driftguard
APP_NAMESPACE=driftguard
# the operator runs in its own namespace and watches only the application namespace; listing its
# own namespace in watchNamespaces makes the chart render the same RoleBindings twice
STRIMZI_NAMESPACE=strimzi
STRIMZI_VERSION=0.45.0
KEDA_VERSION=2.16.1
KPS_VERSION=66.3.1
export KUBECONFIG="${PWD}/.kube/config"
mkdir -p .kube

if kind get clusters 2> /dev/null | grep -q .; then
  echo "A kind cluster already exists: $(kind get clusters | tr '\n' ' '). Run 'make k8s-down'." >&2
  exit 1
fi
./scripts/check_stack_free.sh k8s

set -a
# shellcheck disable=SC1091
source .env
set +a
: "${ADMIN_TOKEN:?ADMIN_TOKEN must be set in .env}"
: "${IP_HASH_SALT:?IP_HASH_SALT must be set in .env}"
: "${GF_ADMIN_PASSWORD:?GF_ADMIN_PASSWORD must be set in .env}"
for name in ADMIN_TOKEN IP_HASH_SALT GF_ADMIN_PASSWORD; do
  value="${!name}"
  if [[ ${#value} -lt 16 || "${value,,}" == "change-me" ]]; then
    echo "${name} is a placeholder or shorter than 16 characters; run 'make env'." >&2
    exit 1
  fi
done

kind create cluster --config deploy/k8s/kind-config.yaml --kubeconfig "${KUBECONFIG}"
docker build -f docker/app.Dockerfile -t driftguard-app:dev .
kind load docker-image driftguard-app:dev --name "${CLUSTER}"

helm repo add strimzi https://strimzi.io/charts/ --force-update
helm repo add kedacore https://kedacore.github.io/charts --force-update
helm repo add prometheus-community https://prometheus-community.github.io/helm-charts --force-update

# every install is helm upgrade --install, so a re-run converges instead of failing on existing
# releases; the application namespace must exist before the operator creates RoleBindings in it
for namespace in "${APP_NAMESPACE}" monitoring; do
  kubectl create namespace "${namespace}" --dry-run=client -o yaml | kubectl apply -f -
done
helm upgrade --install kube-prometheus-stack prometheus-community/kube-prometheus-stack \
  --version "${KPS_VERSION}" --namespace monitoring \
  -f deploy/k8s/kube-prometheus-values.yaml \
  --set grafana.adminPassword="${GF_ADMIN_PASSWORD}" --wait --timeout 10m
helm upgrade --install strimzi strimzi/strimzi-kafka-operator --version "${STRIMZI_VERSION}" \
  --namespace "${STRIMZI_NAMESPACE}" --create-namespace \
  --set watchNamespaces="{${APP_NAMESPACE}}" --wait
helm upgrade --install keda kedacore/keda --version "${KEDA_VERSION}" --namespace keda --create-namespace \
  --wait

kubectl apply -f deploy/k8s/strimzi/kafka.yaml
kubectl wait kafka/driftguard -n driftguard --for=condition=Ready --timeout=10m
kubectl apply -f deploy/k8s/strimzi/topics.yaml

# no --wait: serving readiness needs the champion that the bootstrap Job creates, so waiting here
# would deadlock; wait for the Job first and then for every Deployment
helm upgrade --install driftguard deploy/k8s/charts/driftguard --namespace "${APP_NAMESPACE}" \
  -f deploy/k8s/values-kind.yaml \
  --set secrets.adminToken="${ADMIN_TOKEN}" --set secrets.ipHashSalt="${IP_HASH_SALT}" \
  --timeout 5m
kubectl apply -f deploy/k8s/keda/scaledobject.yaml
kubectl wait --for=condition=complete job/driftguard-bootstrap -n driftguard --timeout=45m
kubectl wait --for=condition=available deployment --all -n driftguard --timeout=15m
echo "DriftGuard is running on kind in its older mode, which retrains on drift signals (DECISIONS D-059)"
echo "Serving http://127.0.0.1:8001, Prometheus :9090, Grafana :3000"
