# Autonomous ML Workload Scheduler - Production GCP Cloud Run & Multimodal Engine

This repository implements the **Autonomous ML Workload Scheduling Agent** containerized and deployed to **Google Cloud Platform (Cloud Run, Firestore, Pub/Sub, Cloud Workflows, and Compute Engine VM targets)**, featuring a rich **Multimodal Observability Dashboard**, Google Agent Development Kit (ADK), Gemini, and a deterministic scheduling control plane.

---

## High-Level Architecture & Separation of Concerns

```
                 ┌──────────────────────────────────────────────────────────────┐
                 │                External / System Workload Events             │
                 │ (JOB_SUBMITTED, JOB_FAILED, RESOURCE_SPIKE, DEADLINE, etc.)  │
                 └──────────────────────────────┬───────────────────────────────┘
                                                │
                                                ▼
                 ┌──────────────────────────────────────────────────────────────┐
                 │             Pub/Sub Event Transport Adapter                  │
                 │   (LocalInMemoryPubSub / CloudPubSubAdapter on GCP Pub/Sub)  │
                 └──────────────────────────────┬───────────────────────────────┘
                                                │
                                                ▼
                 ┌──────────────────────────────────────────────────────────────┐
                 │                 Idempotent Event Processor                   │
                 │   (Deduplication Cache, Retry Backoff, Envelope Validation)  │
                 └──────────────────────┬───────────────────────┬───────────────┘
                                        │                       │
                                        ▼                       ▼
            ┌─────────────────────────────────────────┐ ┌─────────────────────────────────┐
            │   Gemini / Google ADK Agent             │ │      Storage Repository Layer   │
            │  Decides *WHAT* actions to perform      │ │  (Jobs, Resources, Executions,  │
            └───────────────────┬─────────────────────┘ │   Events, Audit Decisions)      │
                                │                       └────────────────┬────────────────┘
                                ▼                                        │
            ┌─────────────────────────────────────────┐                  │
            │   Google Cloud Workflows Orchestration  │                  │
            │  Orchestrates *HOW* multi-step pipelines├──────────────────┘
            │  execute in sequence                    │
            └───────────────────┬─────────────────────┘
                                │
                                ▼
            ┌─────────────────────────────────────────┐
            │  Deterministic Scheduler Control Plane  │
            │  Validates *WHETHER* actions are safe   │
            │  (Single Source of Truth & Authority)   │
            └───────────────────┬─────────────────────┘
                                │
                                ▼
            ┌─────────────────────────────────────────┐
            │       ClusterBackend Protocol           │
            │       (src/scheduler/control_plane)     │
            └───────────────┬─────────────────┬───────┘
                            │                 │
                            ▼                 ▼
          ┌─────────────────────────┐  ┌─────────────────────────┐
          │    ClusterSimulator     │  │  ComputeEngineAdapter   │
          │ (Local in-memory engine)│  │ (Compute Engine VM REST)│
          └─────────────────────────┘  └────────────┬────────────┘
                                                    │
                                                    ▼ (HTTP / Port 8080)
                                       ┌─────────────────────────┐
                                       │   VMSchedulerDaemon     │
                                       │ (/opt/ml-scheduler/)    │
                                       │ • jobs.yaml             │
                                       │ • resources.yaml        │
                                       │ • state.yaml            │
                                       │ • Subprocess Telemetry  │
                                       └─────────────────────────┘

                               ▲
                               │ State Inspection & Event Subscriptions
                               │
            ┌──────────────────┴────────────────────────────────────────┐
            │   Observability Dashboard & Multimodal UX Engine          │
            │   (FastAPI REST/SSE Server • Port 8000 on Cloud Run)      │
            │                                                           │
            │   ┌───────────────────────────────────────────────────┐   │
            │   │ Stream 1: Physical Cluster & Hardware Telemetry   │   │
            │   │ (GPU/CPU/RAM Gauges, Node Badges, Power/Temp)     │   │
            │   ├───────────────────────────────────────────────────┤   │
            │   │ Stream 2: Workload Queue & State Machine          │   │
            │   │ (Priority Badges, Status Chips, Urgency Alerts)   │   │
            │   ├───────────────────────────────────────────────────┤   │
            │   │ Stream 3: Autonomous Reasoning Chronicle (7 Steps)│   │
            │   │ (Pub/Sub → Gemini Reason → Workflows → Verify)    │   │
            │   ├───────────────────────────────────────────────────┤   │
            │   │ Stream 4: Decision Audit & Correlation Inspector  │   │
            │   │ (Firestore Memory Records, Timeline Diff, Search) │   │
            │   └───────────────────────────────────────────────────┘   │
            └───────────────────────────────────────────────────────────┘
```

---

## Production GCP Deployment & Infrastructure

### 1. Multi-Stage Docker Container (`Dockerfile`)
- Optimized multi-stage build (<250MB) for fast cold starts on Google Cloud Run.
- Executes as unprivileged user `appuser` (`uid=10001`).
- Dynamically responds to `$PORT` and provides deep health check diagnostics.

```bash
# Build and run locally with Docker Compose
docker compose up --build
```

### 2. Automated GCP Deployment Script (`scripts/deploy.sh`)
Automates complete resource provisioning, IAM least-privilege binding, artifact build, and Cloud Run deployment:

```bash
export GCP_PROJECT_ID="your-gcp-project-id"
export GCP_REGION="us-central1"

./scripts/deploy.sh
```

The script performs:
1. Enables GCP APIs (`run`, `firestore`, `pubsub`, `workflows`, `compute`, `iam`, `artifactregistry`, `cloudbuild`).
2. Creates runtime Service Account `ml-scheduler-sa@${PROJECT_ID}.iam.gserviceaccount.com` with least-privilege roles:
   - `roles/datastore.user` (Firestore state & audit persistence)
   - `roles/pubsub.editor` (Pub/Sub event transport)
   - `roles/workflows.invoker` (Cloud Workflows orchestration)
   - `roles/compute.viewer` (Compute Engine VM telemetry)
3. Provisions Pub/Sub topic `ml-scheduler-events` and subscription `ml-scheduler-events-sub`.
4. Deploys Cloud Workflows definition `multi-step-reschedule`.
5. Builds and pushes container image to Artifact Registry.
6. Provisions Compute Engine VM workload target (`ml-workload-node-1`) with startup daemon.
7. Deploys Cloud Run service (`ml-scheduler-service`) and outputs the live service URL.

### 3. Declarative Infrastructure as Code (`terraform/`)
Complete Terraform manifests (`main.tf`, `variables.tf`, `outputs.tf`) for declarative reproducible provisioning:

```bash
cd terraform
terraform init
terraform apply -var="project_id=your-gcp-project-id"
```

---

## Observability Dashboard & Multimodal UX Engine

The dashboard delivers four synchronized visual streams designed for the **Best Multimodal UX** category:

### 1. Physical Cluster & Hardware Telemetry Stream
- **Cluster Capacity Progress Bars**: Real-time allocation gauges for GPU (VRAM), CPU cores, and system memory.
- **Node Hardware Cards**: Individual compute node cards (`node-gpu-a100-1`, `node-gpu-t4-1`, `node-cpu-highmem-1`) featuring live status badges (`BUSY`, `IDLE`, `OFFLINE`), temperatures, power draw, and currently running workload IDs.

### 2. Workload Queue & State Machine Stream
- **Priority Badges**: Visual coding for `CRITICAL` (pulsing red alert), `HIGH` (amber), `MEDIUM` (blue), and `LOW` (slate).
- **State Machine Chips**: Live status indicators (`RUNNING`, `PAUSED`, `QUEUED`, `COMPLETED`, `FAILED`).
- **Urgency Alert Banners**: Automatically flags workloads approaching deadline thresholds requiring preemption.

### 3. Live Agent Reasoning Chronicle (7-Step Multimodal Stream)
Tracks every autonomous event resolution across all 7 pipeline stages:
1. `[1. EVENT_RECEIVED]`: Ingress from Pub/Sub topic.
2. `[2. AGENT_WAKEUP]`: Agent runner activated.
3. `[3. INSPECTING_CLUSTER]`: Cluster state and queue introspection tool execution.
4. `[4. GEMINI_REASONING]`: Policy evaluation and LLM decision formulation.
5. `[5. WORKFLOW_TRIGGERED]`: Multi-step Cloud Workflows pipeline invocation.
6. `[6. ACTION_EXECUTED]`: State mutations applied via deterministic scheduler authority.
7. `[7. STATE_VERIFIED]`: Post-action invariant verification and sanity check.

### 4. Decision Audit & Correlation Inspector
- **Full Traceability**: Search by `correlation_id` across all decisions, actions, and activities.
- **Audit Records**: Direct inspection of persisted Firestore records with `triggering_event`, `selected_action`, `reasoning_summary`, and `expected vs actual outcome`.

### Interactive Demo Scenario Control Bar
- **Submit Critical LLM Job (`🚀`)**: Submits an urgent fine-tuning job requiring immediate preemption of lower-priority workloads.
- **Simulate Resource Spike (`⚡`)**: Induces CPU/memory contention to trigger proactive rebalancing.
- **Simulate Job Failure (`💥`)**: Simulates CUDA Out of Memory (OOM) and activates autonomous failure recovery workflows.
- **Reset Cluster State (`🔄`)**: Restores cluster, queues, and chronicle to initial clean state.

---

## Launching the Local Observability Dashboard

```bash
# Run local dashboard server
.venv/bin/python run_dashboard.py

# Or via Uvicorn module runner
.venv/bin/python -m scheduler.dashboard.server --port 8000 --backend simulator
```

Open your browser to: **`http://localhost:8000`**

### REST & SSE Observability API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Service health status with deep subsystem connectivity diagnostics |
| `GET` | `/api/v1/cluster/state` | Point-in-time cluster snapshot, utilization %, node details |
| `GET` | `/api/v1/jobs` | Workload queue enriched with urgency countdowns and priority badges |
| `GET` | `/api/v1/resources` | Compute node allocations, capacity, and telemetry |
| `GET` | `/api/v1/telemetry` | Real-time training loss curves and hardware metrics |
| `GET` | `/api/v1/events/activity` | 7-stage agent reasoning chronicle (supports `?correlation_id=...`) |
| `GET` | `/api/v1/decisions` | Immutable decision audit records (supports `?correlation_id=...`) |
| `POST` | `/api/v1/scenarios/trigger_critical_job` | Trigger critical job preemption demo scenario |
| `POST` | `/api/v1/scenarios/trigger_resource_spike` | Trigger resource spike contention demo scenario |
| `POST` | `/api/v1/scenarios/trigger_job_failure` | Trigger job failure and recovery demo scenario |
| `POST` | `/api/v1/scenarios/reset` | Reset simulator, repository memory, and chronicle |
| `GET` | `/api/v1/stream/events` | Real-time Server-Sent Events (SSE) stream |
| `GET` | `/` | Single-page HTML Multimodal Observability Dashboard UI |

---

## Compute Engine VM Control Plane (`/opt/ml-scheduler/`)

The Compute Engine VM daemon manages node-level execution and declarative state synchronization:
- **Declarative YAML Layout**:
  - `/opt/ml-scheduler/jobs.yaml`: Desired and actual workload metadata and status.
  - `/opt/ml-scheduler/resources.yaml`: Hardware accelerator and node specifications.
  - `/opt/ml-scheduler/state.yaml`: Point-in-time cluster summary snapshot.
  - `/opt/ml-scheduler/daemon.py`: Background reconciliation service and typed FastAPI control plane.
- **Process Reconciliation & Telemetry**:
  - Reconciles desired declarative YAML state with actual local workload execution.
  - Simulates training progress (`epoch`, `progress_pct`, `loss`, CPU usage %, memory MB).
  - Handles process pause/resume signaling and terminal cleanup.
- **Security Invariant**: Strictly forbids arbitrary shell commands or code execution. Exposes exclusively typed REST endpoints with verified Pydantic schema payloads.

---

## Declarative Workflow Definitions

Workflows are defined declaratively in Google Cloud Workflows YAML specifications:

- **`src/scheduler/workflows/yaml/multi_step_reschedule.workflows.yaml`**:
  - **Step 1**: `validate_parameters`: Validates requested operation against cluster state.
  - **Step 2**: `validate_compatibility`: Validates target job requirements against target node capacity.
  - **Step 3**: `pause_conflicting_workload`: Safely preempts lower-priority workload if needed.
  - **Step 4**: `allocate_resource`: Verifies resource availability and capacity allocation.
  - **Step 5**: `start_target_workload`: Starts or resumes the target workload on the allocated resource.
  - **Step 6**: `verify_invariants`: Runs `verify_job` and `verify_cluster` state validation.
  - **Step 7**: `record_decision`: Persists execution audit and telemetry into Firestore / `DecisionRepository`.

- **`src/scheduler/workflows/yaml/failure_recovery.workflows.yaml`**:
  - **Step 1**: `inspect_failure`: Inspects job failure details and root cause.
  - **Step 2**: `find_alternative_resource`: Discovers compatible, healthy compute nodes.
  - **Step 3**: `select_recovery_action`: Selects restart or migration strategy.
  - **Step 4**: `execute_recovery_action`: Re-allocates and launches the workload.
  - **Step 5**: `verify_recovered_state`: Confirms recovered job status and node utilization.
  - **Step 6**: `record_recovery_outcome`: Persists recovery decision record into audit memory.

---

## Storage & Audit Memory Architecture

The repository pattern abstracts persistent storage across multiple backends:
- **`InMemoryStorageRepository`**: High-speed, zero-dependency storage for local unit tests and offline execution.
- **`FirestoreStorageRepository`**: Production-ready storage adapter for Google Cloud Firestore.

### Firestore Collections & Document Schemas
- `/jobs/{job_id}`: Persisted workload configurations, priorities, and runtime requirements.
- `/resources/{resource_id}`: Hardware accelerators and compute node specifications.
- `/events/{event_id}`: Audit log of incoming Pub/Sub and telemetry events.
- `/decisions/{decision_id}`: Immutable record of agent reasoning, workflow steps, and post-action verification results.
- `/executions/{execution_id}`: Completed and historical workload execution statistics and runtimes.

---

## Credential Safety Guarantee

The [`sanitize_payload`](file:///home/ubuntu/ml_hackathon_agent/src/scheduler/storage/firestore_adapter.py) sanitizer automatically and recursively strips sensitive environment variables, API keys (e.g., `GEMINI_API_KEY`), auth tokens, and secrets from all documents prior to persistence in Firestore.

---

## Running Automated Tests

Run the full pytest suite (99 tests covering Cloud Run E2E deployment, Observability Dashboard, Compute Engine VM Adapter, Cloud Workflows Orchestration, Firestore Audit Memory, Pub/Sub Event Transport, ADK Agent, and Deterministic Control Plane):

```bash
.venv/bin/pytest -v
```

## Running the Interactive Demo

```bash
.venv/bin/python demo.py
```
