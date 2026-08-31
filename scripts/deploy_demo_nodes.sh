#!/bin/bash
# =============================================================================
# Automated GCP Infrastructure Setup Script - Provision 3 Real GCE Demo Nodes
# Runs a real-time psutil Telemetry Daemon reporting directly to Firestore (/resources)
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STARTUP_SCRIPT="${SCRIPT_DIR}/gce_daemon_startup.sh"

PROJECT_ID="${GCP_PROJECT_ID:-$(gcloud config get-value project 2>/dev/null || echo "")}"
ZONE="${GCP_ZONE:-us-central1-a}"
SA_NAME="ml-scheduler-sa"

if [ -z "${PROJECT_ID}" ]; then
  echo "❌ ERROR: GCP_PROJECT_ID is not set. Run 'gcloud config set project <PROJECT_ID>' or export GCP_PROJECT_ID."
  exit 1
fi

echo "==============================================================================="
echo " 🚀 Provisioning 3 Real GCE Demo Nodes with Real-Time psutil Telemetry Daemon"
echo " Project: ${PROJECT_ID} | Zone: ${ZONE}"
echo "==============================================================================="

# Ensure Service Account has datastore user role for direct Firestore updates
SA_EMAIL="${SA_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"
if ! gcloud iam service-accounts describe "${SA_EMAIL}" --project="${PROJECT_ID}" &>/dev/null; then
  echo "Creating service account: ${SA_EMAIL}..."
  gcloud iam service-accounts create "${SA_NAME}" \
    --display-name="Autonomous ML Scheduler Runtime SA" \
    --project="${PROJECT_ID}"
fi

echo "Binding roles/datastore.user to ${SA_EMAIL}..."
gcloud projects add-iam-policy-binding "${PROJECT_ID}" \
  --member="serviceAccount:${SA_EMAIL}" \
  --role="roles/datastore.user" \
  --condition=None \
  --quiet

NODES=("node-gpu-a100-1" "node-gpu-t4-1" "node-cpu-highmem-1")

for NODE in "${NODES[@]}"; do
  echo "Provisioning GCE VM: ${NODE}..."
  
  # Delete existing VM if it exists to ensure clean state
  if gcloud compute instances describe "${NODE}" --zone="${ZONE}" --project="${PROJECT_ID}" &>/dev/null; then
    echo "  Instance ${NODE} exists. Deleting prior instance for clean state..."
    gcloud compute instances delete "${NODE}" --zone="${ZONE}" --project="${PROJECT_ID}" --quiet
  fi

  gcloud compute instances create "${NODE}" \
      --project="${PROJECT_ID}" \
      --zone="${ZONE}" \
      --machine-type="e2-standard-2" \
      --service-account="${SA_EMAIL}" \
      --scopes=cloud-platform \
      --metadata="NODE_ID=${NODE}" \
      --metadata-from-file="startup-script=${STARTUP_SCRIPT}"
done

echo "==============================================================================="
echo " ✅ Successfully provisioned 3 GCE demo nodes with live psutil telemetry daemons!"
echo "==============================================================================="
