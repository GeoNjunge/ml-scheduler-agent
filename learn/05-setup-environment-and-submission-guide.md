# 05. Setup, Environment & Submission Readiness Guide

> **Target Audience:** Hackathon Judges, Evaluators, and DevOps Engineers setting up or reviewing the Autonomous ML Workload Scheduler for demonstration, grading, or production deployment.

---

## 📋 1. Prerequisites Checklist

### A. Credentials & Access Requirements

| Credential / Resource | Purpose | Required for Mock Mode? | Required for Cloud Mode? | How to Obtain |
| :--- | :--- | :--- | :--- | :--- |
| **Google Gemini API Key** | Powers LLM cognitive reasoning & preemption strategies | ❌ *Optional (Mock heuristic auto-fallback)* | ✅ **Required** | Free from [Google AI Studio](https://aistudio.google.com/app/apikey) |
| **Google Cloud Project** | Host for Cloud Run, Pub/Sub, Firestore, Workflows | ❌ *Not needed* | ✅ **Required** | Create in [GCP Console](https://console.cloud.google.com/) |
| **`gcloud` CLI** | GCP deployment & resource provisioning tool | ❌ *Not needed* | ✅ **Required** | [Google Cloud SDK](https://cloud.google.com/sdk/docs/install) |
| **Python 3.12+** | Runtime environment for scheduler & tests | ✅ **Required** | ✅ **Required** | Standard system package |
| **Docker & Docker Compose** | Containerized execution | ❌ *Optional* | ❌ *Optional* | [Docker Desktop / Engine](https://docs.docker.com/engine/install/) |

---

### B. Enable GCP Services & APIs

If deploying to live Google Cloud Platform infrastructure, run the following command to enable all required GCP APIs in your project:

```bash
export GCP_PROJECT_ID="your-project-id"

gcloud services enable \
  run.googleapis.com \
  firestore.googleapis.com \
  pubsub.googleapis.com \
  workflows.googleapis.com \
  compute.googleapis.com \
  iam.googleapis.com \
  artifactregistry.googleapis.com \
  cloudbuild.googleapis.com \
  --project="${GCP_PROJECT_ID}"
```

---

### C. Provision Least-Privilege Service Account (IAM)

To ensure strict security compliance, create a dedicated Service Account with minimal necessary roles:

```bash
# 1. Create service account
gcloud iam service-accounts create ml-scheduler-sa \
  --display-name="Autonomous ML Scheduler Runtime Account" \
  --project="${GCP_PROJECT_ID}"

# 2. Grant least-privilege roles
for role in \
  roles/datastore.user \
  roles/pubsub.editor \
  roles/workflows.invoker \
  roles/compute.viewer \
  roles/run.invoker; do
    gcloud projects add-iam-policy-binding "${GCP_PROJECT_ID}" \
      --member="serviceAccount:ml-scheduler-sa@${GCP_PROJECT_ID}.iam.gserviceaccount.com" \
      --role="${role}"
done
```

---

## 🚀 2. Local vs. Cloud Execution Modes

The architecture is built on the **`ClusterBackend` Protocol** and pluggable storage interfaces. It supports two primary runtime modes:

```
┌────────────────────────────────────────┐    ┌────────────────────────────────────────┐
│     MODE A: LOCAL MOCK / SIMULATOR     │    │       MODE B: FULL GCP CLOUD RUN       │
│                                        │    │                                        │
│ • Zero GCP Cost ($0.00)                │    │ • Real Cloud Run Serverless Service    │
│ • No API keys required                 │    │ • Live Pub/Sub & Firestore Memory      │
│ • Deterministic fast in-memory physics │    │ • Real Compute Engine VM Node Daemon   │
│ • Ideal for instant judge evaluation   │    │ • Real Google Cloud Workflows Engine   │
└────────────────────────────────────────┘    └────────────────────────────────────────┘
```

---

### Mode A: Local Mock / Simulator Mode (Zero GCP Cost, Instant Start)

This mode runs entirely on your local machine using in-memory state machines and synthetic telemetry generators. **No GCP project, billing, or API keys are required.**

#### 1. Setup Environment
```bash
# Clone repository
git clone https://github.com/GeoNjunge/ml-scheduler-agent.git
cd ml-scheduler-agent

# Create virtual environment & install dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -e .

# Copy environment template
cp .env.example .env
```

#### 2. Verify with Test Suite
Run the 99-test comprehensive verification suite:
```bash
pytest -v
```
*Expected Output:* `99 passed in ~7s`.

#### 3. Launch Observability Dashboard
```bash
python run_dashboard.py
```
Open your browser to: **`http://127.0.0.1:8000`**

---

### Mode B: Full GCP Cloud Production Mode

This mode deploys the containerized service to Cloud Run with live Pub/Sub, Firestore persistent collections, Cloud Workflows orchestration, and a Compute Engine VM daemon.

#### 1. Configure `.env`
Edit your `.env` file with your live GCP credentials:
```env
GEMINI_API_KEY=AIzaSyYourRealGeminiApiKey
GCP_PROJECT_ID=your-live-project-id
GCP_REGION=us-central1
WORKLOAD_BACKEND=gcp_vm
GCP_VM_BASE_URL=http://<VM_INTERNAL_IP>:8080
USE_MOCK_CLOUD_SERVICES=false
```

#### 2. Execute Automated Deployment Script
Run the automated deployment script located in `scripts/deploy.sh`:
```bash
chmod +x scripts/deploy.sh
./scripts/deploy.sh
```

The script automatically:
1. Enables all required GCP APIs.
2. Creates the `ml-scheduler-sa` service account with least-privilege IAM bindings.
3. Builds the production multi-stage Docker container image (<250MB).
4. Deploys the Cloud Run service on port 8000.
5. Initializes the Compute Engine VM daemon (`/opt/ml-scheduler/daemon.py`).
6. Deploys the declarative Cloud Workflows (`multi-step-reschedule.workflows.yaml`).
7. Outputs the live HTTPS URL for the Cloud Run dashboard.

---

### Alternative: Full-Stack Docker Compose (Zero Dependency)

To run the entire multi-container stack locally (FastAPI Dashboard + Local VM Node Daemon):
```bash
docker-compose up --build
```
Access the dashboard at `http://localhost:8000`.

---

## ⏱️ 3. 15-Minute Crash Course for Demo & Judging

When presenting or demonstrating the Autonomous ML Workload Scheduler, follow this structured walkthrough:

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                       15-MINUTE DEMO RUNBOOK                                │
│                                                                             │
│  [00:00 - 02:00]  Open Dashboard & Explain 4 Synchronized Visual Streams   │
│  [02:00 - 05:00]  Trigger "Submit Critical LLM Job" Preemption Scenario     │
│  [05:00 - 08:00]  Inspect 7-Stage Reasoning Stepper & Firestore Audit Diff  │
│  [08:00 - 11:00]  Trigger "Resource Spike" & "Job Failure" Self-Healing     │
│  [11:00 - 15:00]  Q&A: Strict Safety Boundary & Invariant Proofs            │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

### Key Demonstration Steps

1. **Tour the 4-Stream Multimodal Dashboard (`http://localhost:8000`):**
   - **Stream 1 (Top Left):** Point out the live GPU VRAM and CPU utilization gauges across `gpu-node-a100-01` and `gpu-node-a100-02`.
   - **Stream 2 (Top Right):** Point out the active workloads—notice `job-batch-opt-01` (Low Priority) occupying GPU 0.
   - **Stream 3 (Bottom Left):** Point out the 7-Stage Agent Reasoning Stepper in standby mode.
   - **Stream 4 (Bottom Right):** Point out the Decision Audit Log with correlation search.

2. **Trigger the Critical Job Preemption Demo:**
   - Click the purple **"⚡ Trigger Critical Job"** button in the top action bar.
   - *What happens under the hood:*
     1. An asynchronous `JOB_SUBMITTED` event (`priority: CRITICAL`, `gpu_required: 1.0`, `deadline: 15 min`) is published to Pub/Sub with correlation ID `corr-crit-job-...`.
     2. The **Idempotent Deduplication Processor** validates the envelope hash and forwards the event.
     3. The **ADK Gemini Agent** inspects cluster state, detects zero free GPU capacity, evaluates preemption policies, and identifies `job-batch-opt-01` (Low Priority) as the optimal preemption candidate.
     4. The **Cloud Workflows Engine** executes the 7-step orchestrated pipeline:
        - `validate_parameters` $\to$ `pause_job(job-batch-opt-01)` $\to$ `start_job(job-critical-lora-01)` $\to$ `verify_cluster`.
     5. The **Control Plane** verifies all capacity invariants ($\sum \text{allocated} \le \text{capacity}$).
     6. **Firestore Memory** records the audit snapshot with before/after state diffs.
     7. **SSE Stream** updates the browser in real time: the critical job transitions to `RUNNING`, the batch job transitions to `PAUSED`, and the 7-step stepper displays completed green checkmarks.

3. **Inspect the Decision Audit Log:**
   - In Stream 4, click on the latest decision entry.
   - Highlight the **Structured Before/After State Diff**, showing the exact status change from `QUEUED` to `RUNNING` and GPU slice reallocation.
   - Demonstrate the **Credential Safety Sanitizer**: point out that all internal tokens and API keys are redacted as `***REDACTED***`.

4. **Demonstrate Self-Healing on Hardware Spike:**
   - Click **"🔥 Simulate Resource Spike"** or **"💥 Simulate Job Failure"**.
   - Watch the agent autonomously catch the failure event, trigger `failure_recovery.workflows.yaml`, and reschedule or quarantine the job.

---

### Frequently Asked Questions by Technical Judges

#### Q1: "What prevents Gemini from hallucinating and crashing the cluster?"
> **Answer:** *The Strict Safety Boundary Invariant. Gemini is never given direct access to OS execution, shell commands, or raw database mutations. All actions are proposed through typed Google ADK tools. The Deterministic Scheduler Control Plane acts as the single authority: it validates state machine transitions, non-negative capacity constraints, and workload protection rules. If the LLM proposes an invalid action, the control plane rejects it with an explicit error code before any mutation occurs.*

#### Q2: "Why use Google Cloud Workflows instead of having the LLM call individual tools one by one?"
> **Answer:** *Direct tool mutation is dangerous in multi-step preemption. If the agent pauses a batch job in step 1, but suffers a network timeout before step 2 (starting the urgent job), the cluster is left in a broken, half-executed state. Google Cloud Workflows executes the entire multi-step state machine (`validate` $\to$ `pause` $\to$ `allocate` $\to$ `start` $\to$ `verify`) atomically and serverlessly, with automatic step rollback if any invariant check fails.*

#### Q3: "How does the system switch between local testing and real Compute Engine VMs?"
> **Answer:** *Via the `ClusterBackend` Protocol interface. Both `ClusterSimulator` and `ComputeEngineAdapter` implement the exact same typed Python protocol. By toggling the `WORKLOAD_BACKEND` environment variable between `simulator` and `gcp_vm`, the control plane, ADK tools, workflows, and dashboard communicate seamlessly with either in-memory mocks or a real REST daemon running at `/opt/ml-scheduler/daemon.py` on a Google Cloud VM—with zero code changes.*

---

## 📁 4. Summary of Key Files

```
ml-scheduler-agent/
├── .env.example                               # Environment template with defaults
├── Dockerfile                                 # Multi-stage production container (<250MB)
├── docker-compose.yml                         # Zero-dependency local full-stack runner
├── pyproject.toml                             # Package configuration & dependencies
├── run_dashboard.py                           # Single-command dashboard launcher
├── scripts/
│   ├── deploy.sh                              # Complete GCP production deployment script
│   └── vm_startup.sh                          # Compute Engine VM daemon startup script
├── terraform/
│   ├── main.tf                                # GCP Cloud Run, Pub/Sub, Workflows IaC
│   ├── variables.tf                           # Terraform variable declarations
│   └── outputs.tf                             # Output endpoints and service URLs
├── src/scheduler/
│   ├── agent/                                 # Google ADK agent & Gemini 2.0 tools
│   ├── control_plane/                         # Deterministic safety authority & policies
│   ├── compute_engine/                        # Compute Engine VM adapter & REST daemon
│   ├── dashboard/                             # FastAPI SSE backend & 4-stream HTML UI
│   ├── domain/                                # Core immutable data models & entities
│   ├── events/                                # Pub/Sub adapter & idempotent processor
│   ├── storage/                               # Firestore persistent memory repository
│   └── workflows/                             # Cloud Workflows YAML & runner adapter
└── tests/                                     # 99 comprehensive automated tests
```
