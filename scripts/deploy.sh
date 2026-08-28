#!/usr/bin/env bash
# =============================================================================
# Autonomous ML Workload Scheduler - GCP Production Deployment Automation
# Deploys Cloud Run, Firestore, Pub/Sub, Workflows, and Compute Engine VM Daemon
# =============================================================================

set -euo pipefail

# -----------------------------------------------------------------------------
# Configuration & Defaults
# -----------------------------------------------------------------------------
PROJECT_ID="${GCP_PROJECT_ID:-$(gcloud config get-value project 2>/dev/null || echo "")}"
REGION="${GCP_REGION:-us-central1}"
ZONE="${GCP_ZONE:-us-central1-a}"
IMAGE_NAME="ml-scheduler-service"
IMAGE_TAG="${IMAGE_TAG:-latest}"
REPO_NAME="ml-scheduler-repo"
SERVICE_NAME="ml-scheduler-service"
SA_NAME="ml-scheduler-sa"
TOPIC_NAME="ml-scheduler-events"
SUB_NAME="ml-scheduler-events-sub"
VM_NAME="ml-workload-node-1"
WORKFLOW_NAME="multi-step-reschedule"

echo "==============================================================================="
echo " 🚀 Deploying Autonomous ML Workload Scheduler to Google Cloud Platform"
echo "==============================================================================="
echo " Project ID:       ${PROJECT_ID}"
echo " Region:           ${REGION}"
echo " Zone:             ${ZONE}"
echo " Service Name:     ${SERVICE_NAME}"
echo " Service Account:  ${SA_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"
echo "==============================================================================="

if [[ -z "${PROJECT_ID}" ]]; then
  echo "❌ ERROR: GCP_PROJECT_ID is not set. Run 'gcloud config set project <PROJECT_ID>' or export GCP_PROJECT_ID."
  exit 1
fi

# -----------------------------------------------------------------------------
# Step 1: Enable Required GCP APIs
# -----------------------------------------------------------------------------
echo ""
echo "📦 [1/7] Enabling Google Cloud APIs..."
gcloud services enable \
  run.googleapis.com \
  firestore.googleapis.com \
  pubsub.googleapis.com \
  workflows.googleapis.com \
  compute.googleapis.com \
  iam.googleapis.com \
  artifactregistry.googleapis.com \
  cloudbuild.googleapis.com \
  --project="${PROJECT_ID}"

# -----------------------------------------------------------------------------
# Step 2: Create Least-Privilege IAM Service Account
# -----------------------------------------------------------------------------
echo ""
echo "🔐 [2/7] Configuring Least-Privilege Service Account..."
SA_EMAIL="${SA_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"

if ! gcloud iam service-accounts describe "${SA_EMAIL}" --project="${PROJECT_ID}" &>/dev/null; then
  gcloud iam service-accounts create "${SA_NAME}" \
    --display-name="Autonomous ML Scheduler Runtime SA" \
    --description="Least-privilege service account for Autonomous ML Workload Scheduler on Cloud Run" \
    --project="${PROJECT_ID}"
  echo "✅ Created service account: ${SA_EMAIL}"
else
  echo "ℹ️  Service account ${SA_EMAIL} already exists."
fi

# Bind least-privilege IAM roles
ROLES=(
  "roles/datastore.user"
  "roles/pubsub.editor"
  "roles/workflows.invoker"
  "roles/compute.viewer"
)

for ROLE in "${ROLES[@]}"; do
  echo "   Binding ${ROLE}..."
  gcloud projects add-iam-policy-binding "${PROJECT_ID}" \
    --member="serviceAccount:${SA_EMAIL}" \
    --role="${ROLE}" \
    --condition=None \
    --quiet
done

# -----------------------------------------------------------------------------
# Step 3: Configure Cloud Pub/Sub & Firestore
# -----------------------------------------------------------------------------
echo ""
echo "📨 [3/7] Provisioning Cloud Pub/Sub & Firestore..."

# Create Pub/Sub Topic if not exists
if ! gcloud pubsub topics describe "${TOPIC_NAME}" --project="${PROJECT_ID}" &>/dev/null; then
  gcloud pubsub topics create "${TOPIC_NAME}" --project="${PROJECT_ID}"
  echo "✅ Created Pub/Sub topic: ${TOPIC_NAME}"
fi

# Create Subscription
if ! gcloud pubsub subscriptions describe "${SUB_NAME}" --project="${PROJECT_ID}" &>/dev/null; then
  gcloud pubsub subscriptions create "${SUB_NAME}" \
    --topic="${TOPIC_NAME}" \
    --ack-deadline=60 \
    --project="${PROJECT_ID}"
  echo "✅ Created Pub/Sub subscription: ${SUB_NAME}"
fi

# -----------------------------------------------------------------------------
# Step 4: Deploy Cloud Workflows Definition
# -----------------------------------------------------------------------------
echo ""
echo "⚡ [4/7] Deploying Cloud Workflows Definition..."
WORKFLOW_YAML="src/scheduler/workflows/yaml/multi_step_reschedule.workflows.yaml"

if [[ -f "${WORKFLOW_YAML}" ]]; then
  gcloud workflows deploy "${WORKFLOW_NAME}" \
    --source="${WORKFLOW_YAML}" \
    --location="${REGION}" \
    --service-account="${SA_EMAIL}" \
    --project="${PROJECT_ID}"
  echo "✅ Deployed Cloud Workflow: ${WORKFLOW_NAME}"
fi

# -----------------------------------------------------------------------------
# Step 5: Build & Push Container Image to Artifact Registry
# -----------------------------------------------------------------------------
echo ""
echo "🐳 [5/7] Building and Pushing Container Image..."

# Ensure Artifact Registry repository exists
if ! gcloud artifacts repositories describe "${REPO_NAME}" --location="${REGION}" --project="${PROJECT_ID}" &>/dev/null; then
  gcloud artifacts repositories create "${REPO_NAME}" \
    --repository-format=docker \
    --location="${REGION}" \
    --description="Autonomous ML Scheduler Docker repository" \
    --project="${PROJECT_ID}"
fi

IMAGE_URI="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO_NAME}/${IMAGE_NAME}:${IMAGE_TAG}"

echo "   Submitting Cloud Build for: ${IMAGE_URI}"
gcloud builds submit --tag "${IMAGE_URI}" --project="${PROJECT_ID}" .

# -----------------------------------------------------------------------------
# Step 6: Provision Compute Engine VM Workload Target (Optional / Daemon)
# -----------------------------------------------------------------------------
echo ""
echo "🖥️  [6/7] Ensuring Compute Engine VM Workload Node is available..."
STARTUP_SCRIPT="scripts/vm_startup.sh"

if ! gcloud compute instances describe "${VM_NAME}" --zone="${ZONE}" --project="${PROJECT_ID}" &>/dev/null; then
  echo "   Creating VM instance ${VM_NAME}..."
  gcloud compute instances create "${VM_NAME}" \
    --zone="${ZONE}" \
    --machine-type="e2-standard-4" \
    --service-account="${SA_EMAIL}" \
    --scopes="cloud-platform" \
    --tags="ml-scheduler-node,http-server" \
    --metadata-from-file="startup-script=${STARTUP_SCRIPT}" \
    --project="${PROJECT_ID}"
  echo "✅ Created Compute Engine VM: ${VM_NAME}"
else
  echo "ℹ️  VM instance ${VM_NAME} is active."
fi

# -----------------------------------------------------------------------------
# Step 7: Deploy Cloud Run Service
# -----------------------------------------------------------------------------
echo ""
echo "🚀 [7/7] Deploying Service to Google Cloud Run..."

gcloud run deploy "${SERVICE_NAME}" \
  --image="${IMAGE_URI}" \
  --platform="managed" \
  --region="${REGION}" \
  --service-account="${SA_EMAIL}" \
  --port=8000 \
  --cpu=1 \
  --memory=1Gi \
  --min-instances=0 \
  --max-instances=10 \
  --allow-unauthenticated \
  --set-env-vars="GCP_PROJECT_ID=${PROJECT_ID},GCP_REGION=${REGION},PUBSUB_TOPIC_ID=${TOPIC_NAME},PUBSUB_SUBSCRIPTION_ID=${SUB_NAME},WORKLOAD_BACKEND=simulator,USE_MOCK_CLOUD_SERVICES=false" \
  --project="${PROJECT_ID}"

SERVICE_URL=$(gcloud run services describe "${SERVICE_NAME}" --platform="managed" --region="${REGION}" --format="value(status.url)" --project="${PROJECT_ID}")

echo ""
echo "==============================================================================="
echo " 🎉 DEPLOYMENT COMPLETE!"
echo "==============================================================================="
echo " Cloud Run Service URL: ${SERVICE_URL}"
echo " Observability UI:      ${SERVICE_URL}/"
echo " Health Check Endpoint: ${SERVICE_URL}/health"
echo " REST API Docs:         ${SERVICE_URL}/docs"
echo "==============================================================================="
