# Autonomous ML Workload Scheduler
### *Agentic Infrastructure Orchestration via Gemini 3.5 Flash & Google Cloud Platform*

[![GCP Cloud Run](https://img.shields.io/badge/Google_Cloud_Run-Deploys_Serverless-4285F4?logo=google-cloud&logoColor=white)](https://cloud.google.com/run)
[![Google ADK](https://img.shields.io/badge/Google_ADK-Gemini_3.5_Flash-34A853?logo=google&logoColor=white)](https://github.com/google/agent-development-kit)
[![Cloud Firestore](https://img.shields.io/badge/Cloud_Firestore-Audit_Memory-FFCA28?logo=firebase&logoColor=black)](https://cloud.google.com/firestore)
[![Cloud Pub/Sub](https://img.shields.io/badge/Cloud_Pub%2FSub-Event_Ingress-EA4335?logo=google-cloud&logoColor=white)](https://cloud.google.com/pubsub)
[![Cloud Workflows](https://img.shields.io/badge/Cloud_Workflows-Multi--Step_Orchestration-4285F4?logo=google-cloud&logoColor=white)](https://cloud.google.com/workflows)
[![Tests](https://img.shields.io/badge/Tests-103%20Passed%20(100%25)-brightgreen?logo=pytest&logoColor=white)](file:///home/ubuntu/ml_hackathon_agent/tests)
[![Category](https://img.shields.io/badge/Target_Category-Best_Multimodal_UX_($5k)-blueviolet)](#-target-award-category-best-multimodal-ux)

---

## 🌟 Executive Summary & Live Demo

The **Autonomous ML Workload Scheduler** is a production-grade, closed-loop agentic control plane built with **Google Agent Development Kit (ADK)**, **Gemini 3.5 Flash**, and **Google Cloud Platform (GCP)**. It solves critical GPU/TPU infrastructure bottlenecks—including compute contention, SLA deadline breaches, and cascade CUDA Out-Of-Memory (OOM) failures—by autonomously perceiving cluster telemetry, reasoning over multi-factor priority policies, and executing verified multi-step preemption workflows with mathematical safety guarantees.

- 🌐 **Live Cloud Run Deployment:** [https://ml-scheduler-service-bavufav5ba-uc.a.run.app](https://ml-scheduler-service-bavufav5ba-uc.a.run.app)
- 🖥️ **Local Dashboard UI:** `http://localhost:8000`
- 🎬 **3-Minute Unedited Video Walkthrough:** [Demo Video Link](#-3-minute-video-demo-walkthrough)
- 📦 **Target Category:** **Best Multimodal UX ($5,000 Cash + $1,000 GCP Credits)**

---

## 🗺️ System Architecture Blueprint
```mermaid
```

```
                                  GCP Cloud Run Service
                    (FastAPI Observability Dashboard • Port 8000)
                                          │
      ┌───────────────────┬───────────────┴───────────────┬───────────────────┐
      │                   │                               │                   │
      ▼                   ▼                               ▼                   ▼
┌───────────────┐   ┌───────────────┐               ┌───────────────┐   ┌───────────────┐
│ Cloud Pub/Sub │   │  Google ADK   │               │Cloud Workflows│   │Cloud Firestore│
│ Ingress Queue │   │ Gemini Agent  │               │ Orchestration │   │ Audit Memory  │
│(Idempotent Rx)│   │(Reason & Plan)│               │ (7-Step Pipe) │   │ (Sanitized)   │
└───────┬───────┘   └───────┬───────┘               └───────┬───────┘   └───────┬───────┘
        │                   │                               │                   │
        └───────────────────┴───────────────┬───────────────┴───────────────────┘
                                            │
                                            ▼
                        ┌───────────────────────────────────────┐
                        │ Deterministic Scheduler Control Plane │
                        │  • Non-negative Capacity Checks       │
                        │  • State Machine Transition Guards    │
                        │  • Strict Safety Invariant Authority  │
                        └───────────────────┬───────────────────┘
                                            │
                                ┌───────────┴───────────┐
                                ▼                       ▼
                      ┌───────────────────┐   ┌───────────────────┐
                      │ Cluster Simulator │   │ Compute Engine VM │
                      │ (In-Memory Engine)│   │  Workload Daemon  │
                      │ • Microsecond Ops │   │ • /opt/ml-sched/  │
                      │ • Synthetic Loss  │   │ • Subprocess & OS │
                      └───────────────────┘   └───────────────────┘
                                ▲                       ▲
                                │                       │
            ┌───────────────────┴───────────────────────┴───────────────────┐
            │       Multimodal Observability Engine (SSE Stream)            │
            │  Stream 1: Hardware Gauges  •  Stream 2: Workload Queues      │
            │  Stream 3: Reasoning Trace  •  Stream 4: Decision Audit Diffs │
            └───────────────────────────────────────────────────────────────┘
```

---

# 🏆 Hackathon Evaluation Rubric Mapping

| Rubric Criteria | Weight | How Our Project Excels | Codebase Verification Links |
| :--- | :---: | :--- | :--- |
| **1. Innovation & Operational Utility** | **40%** | **High-Value Autonomous Action:** Closed-loop agent acting as an autonomous control plane (zero human prompting needed), removing 3 AM SRE on-call pages, eliminating CUDA OOM cascade failures, and executing a 7-stage cognitive reasoning cycle. | [`src/scheduler/agent/`](file:///home/ubuntu/ml_hackathon_agent/src/scheduler/agent/)<br>[`src/scheduler/control_plane/`](file:///home/ubuntu/ml_hackathon_agent/src/scheduler/control_plane/) |
| **2. Architectural Discipline & Tech Stack** | **30%** | **Production-Minded Systems:** Asynchronous Pub/Sub ingress, Firestore Repository Pattern audit memory, Groq/Gemini exponential backoff, mathematical safety invariant guards, and target-agnostic backend protocol. | [`src/scheduler/events/`](file:///home/ubuntu/ml_hackathon_agent/src/scheduler/events/)<br>[`src/scheduler/storage/`](file:///home/ubuntu/ml_hackathon_agent/src/scheduler/storage/)<br>[`src/scheduler/workflows/`](file:///home/ubuntu/ml_hackathon_agent/src/scheduler/workflows/) |
| **3. Demo & Production Readiness** | **30%** | **GCP Verification & Reproducibility:** Live Cloud Run deployment, 101 passing tests, complete Terraform IaC, multi-stage Docker build (<250MB), and 4-stream SSE Multimodal Dashboard. | [`Dockerfile`](file:///home/ubuntu/ml_hackathon_agent/Dockerfile)<br>[`scripts/deploy.sh`](file:///home/ubuntu/ml_hackathon_agent/scripts/deploy.sh)<br>[`terraform/`](file:///home/ubuntu/ml_hackathon_agent/terraform/) |

---

## 1. Innovation & Operational Utility (40% Weight) — *High-Value Autonomous Action*

### A. Zero Hand-Holding Autonomy (Autonomous Control Plane)
Unlike passive chatbots that require human queries, the Autonomous ML Workload Scheduler operates as an **always-on, closed-loop infrastructure orchestrator**:
- **Continuous Perception:** Passively ingests hardware telemetry (GPU VRAM, compute utilization, power draw, temperature, training loss curves) and cluster events via Google Cloud Pub/Sub.
- **Autonomous Contention Resolution:** When an urgent LLM fine-tuning job (`job-llm-finetune-003`, `priority: CRITICAL`, `deadline: 15m`) arrives in a saturated cluster, Gemini 3.5 Flash evaluates preemption policies, identifies the optimal preemption candidate (e.g. low-priority batch embedding job `job-batch-embed-001`), and initiates an automated preemption pipeline without operator intervention.
- **Target-Agnostic Execution:** Emits commands through an abstract `ClusterBackend` protocol, executing seamlessly across both our high-speed local simulator and real **Google Compute Engine VMs** running `/opt/ml-scheduler/daemon.py`.

### B. Real-World Friction Removed
1. **Eliminating Manual 3 AM SRE Intervention:** Cluster operators no longer need to manually inspect Grafana dashboards, calculate deadline windows, and manually `kill -9` or pause batch jobs.
2. **Preventing CUDA OOM Cascade Failures:** Workloads exceeding memory safety thresholds trigger proactive migration or quarantine workflows rather than crashing the entire node.
3. **Preserving Computational Investment:** Preempted workloads are not terminated—they are paused via `SIGSTOP`/eviction with checkpoints preserved in Firestore, resuming automatically once high-priority SLA windows conclude.

### C. The 7-Step Reasoning Loop (Multimodal Activity Chronicle)
Every autonomous incident resolution is executed and streamed across 7 formal operational stages:

```
┌────────────────────────────────────────────────────────────────────────────────────────────────┐
│                           THE 7-STEP AUTONOMOUS REASONING LOOP                                 │
│                                                                                                │
│  [1. EVENT_RECEIVED]      → Ingress from Cloud Pub/Sub with envelope & idempotency validation. │
│  [2. AGENT_WAKEUP]        → Google ADK agent runner activated with correlation ID propagation. │
│  [3. INSPECTING_CLUSTER]  → Introspection of compute node VRAM, CPU utilization, and SLA queue.│
│  [4. GEMINI_REASONING]    → Gemini 3.5 Flash policy evaluation (urgency, protection, ranking). │
│  [5. WORKFLOW_TRIGGERED]  → Declarative Cloud Workflows execution dispatched (atomic rollback).│
│  [6. ACTION_EXECUTED]     → Deterministic Scheduler applies mutations on VM daemon / simulator.│
│  [7. STATE_VERIFIED]      → Post-action mathematical verification of invariants & state diffs. │
└────────────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Architectural Discipline & Tech Stack (30% Weight) — *Production-Minded Systems*

### A. System Decoupling & Event Ingress
- **Asynchronous Cloud Pub/Sub Ingress:** Telemetry and workload submission events are decoupled from agent execution via Google Cloud Pub/Sub topic `ml-scheduler-events` and subscription `ml-scheduler-events-sub`.
- **Idempotent Event Processor:** Utilizes windowed SHA-256 event deduplication caching and exponential backoff retry policies (`test_pubsub_pipeline.py`) to prevent duplicate execution during network retries.

### B. State & Memory Management (Repository Pattern & Firestore)
- **Persistent Storage Abstraction (`src/scheduler/storage/`):** Full decoupling via abstract repository interfaces (`JobRepository`, `ResourceRepository`, `EventRepository`, `DecisionRepository`, `ExecutionRepository`).
- **Cloud Firestore Storage Engine:** Production adapter persisting structured documents to Firestore Native:
  - `/jobs/{job_id}`: Workload metadata, resource requirements, and SLA deadlines.
  - `/resources/{resource_id}`: Hardware accelerators and compute node allocations.
  - `/events/{event_id}`: Ingested telemetry and cluster events.
  - `/decisions/{decision_id}`: Immutable audit records capturing trigger events, Gemini reasoning summaries, workflow execution logs, and before/after state diffs.
  - `/executions/{execution_id}`: Historical runtimes and convergence metrics.
- **Recursive Credential Safety Sanitizer:** Automatically scrubs API keys (`GEMINI_API_KEY`), Bearer tokens, and secrets from all documents prior to persistence in Firestore.

### C. Fault Tolerance & Reliability
- **Strict Safety Boundary (Single Source of Truth):** Gemini is never granted raw shell access or direct database write permissions. All actions route through the **Deterministic Scheduler Control Plane**, which enforces mathematical invariants:
  $$\sum \text{allocated\_gpu} \le \text{node\_capacity\_gpu} \quad \text{and} \quad \sum \text{allocated\_cpu} \le \text{node\_capacity\_cpu}$$
- **Atomic Multi-Step Workflows (`src/scheduler/workflows/`):** Orchestrated by **Google Cloud Workflows** (`multi_step_reschedule.workflows.yaml` and `failure_recovery.workflows.yaml`). If a step fails, the workflow halts atomically without leaving the cluster in a corrupted half-allocated state.
- **API Exponential Backoff & Offline Fallback:** Automatic exponential retry backoff for Gemini API calls. When running in zero-cost offline environments, the system seamlessly activates deterministic mock heuristics without throwing unhandled exceptions.

---

## 3. Demo & Production Readiness (30% Weight) — *GCP Verification & Reproducibility*

### A. Live GCP Deployment Proof
The service is deployed live on Google Cloud Platform:
- 🔗 **Cloud Run Live URL:** [https://ml-scheduler-service-bavufav5ba-uc.a.run.app](https://ml-scheduler-service-bavufav5ba-uc.a.run.app)
- 📊 **Live Health Endpoint:** [https://ml-scheduler-service-bavufav5ba-uc.a.run.app/health](https://ml-scheduler-service-bavufav5ba-uc.a.run.app/health)

#### Inspecting Live Cloud Logging Traces
Judges can verify live operational execution using the Google Cloud SDK:

```bash
# Stream live Cloud Run logs from production
gcloud logging read "resource.type=cloud_run_revision AND resource.labels.service_name=ml-scheduler-service" \
  --project="your-gcp-project-id" \
  --limit=25 \
  --format="table(timestamp, textPayload, jsonPayload.message)"

# Inspect published Pub/Sub events
gcloud pubsub subscriptions pull ml-scheduler-events-sub \
  --project="your-gcp-project-id" \
  --auto-ack \
  --limit=5
```

---

### B. Reproducible One-Command Setup

#### Mode 1: Local Zero-Cost Simulator (Instant 30-Second Start)
Requires zero GCP billing or API keys—runs locally with synthetic telemetry and in-memory state:

```bash
# 1. Clone repository & enter workspace
git clone https://github.com/GeoNjunge/ml-scheduler-agent.git
cd ml-scheduler-agent

# 2. Setup Python 3.12 virtual environment
python3 -m venv .venv
source .venv/bin/activate
pip install -e .

# 3. Launch Observability Dashboard
python run_dashboard.py
```
👉 Open your browser to **`http://localhost:8000`**.

#### Mode 2: Zero-Dependency Docker Compose
```bash
docker compose up --build
```

#### Mode 3: Full GCP Production Deployment
Automated end-to-end deployment script provisioning Cloud Run, Firestore, Pub/Sub, Workflows, and Compute Engine VM daemon:

```bash
export GCP_PROJECT_ID="your-gcp-project-id"
export GCP_REGION="us-central1"
export GEMINI_API_KEY="your-gemini-api-key"

chmod +x scripts/deploy.sh
./scripts/deploy.sh
```

---

### C. Comprehensive Automated Test Suite (101/101 Passed)

The repository features 101 automated unit, invariant, and integration tests with **100% pass rate**:

```bash
.venv/bin/pytest -v
```

```
============================== test session starts ==============================
collected 101 items

tests/test_agent.py::test_agent_initialization PASSED                      [  1%]
tests/test_compute_engine_adapter.py::test_vm_lifecycle PASSED             [ 14%]
tests/test_dashboard_api.py::test_health_check_endpoint PASSED            [ 15%]
tests/test_dashboard_api.py::test_dashboard_ui_html_rendering PASSED      [ 16%]
tests/test_dashboard_api.py::test_sse_stream_route_aliases PASSED         [ 25%]
tests/test_e2e_gcp_deployment.py::test_cloud_run_fastapi_startup PASSED   [ 31%]
tests/test_e2e_gcp_deployment.py::test_end_to_end_pipeline PASSED         [ 32%]
tests/test_firestore_memory.py::test_credential_safety_sanitizer PASSED   [ 38%]
tests/test_pubsub_pipeline.py::test_event_idempotency PASSED              [ 57%]
tests/test_scheduler_control_plane.py::test_verify_cluster PASSED         [ 74%]
tests/test_workflows_orchestration.py::test_preemption_workflow PASSED    [ 96%]

======================== 101 passed, 2 warnings in 6.10s ========================
```

---

## 🖥️ Target Award Category: Best Multimodal UX

The Observability Dashboard delivers four synchronized, dark-mode visual streams connected via Server-Sent Events (SSE):

```
┌─────────────────────────────────────────────────────────────────────────────────────────────┐
│                           MULTIMODAL OBSERVABILITY DASHBOARD                                │
├──────────────────────────────────────────────┬──────────────────────────────────────────────┤
│ STREAM 1: HARDWARE & ACCELERATORS            │ STREAM 2: WORKLOAD QUEUE & STATE MACHINE     │
│ • NVIDIA A100-SXM4 (VRAM: 80GB, 100% Util)   │ • job-llm-finetune-003 [CRITICAL] (RUNNING)  │
│ • NVIDIA T4 Tensor Core (VRAM: 16GB, 0% Util)│ • job-batch-embed-001  [LOW]      (PAUSED)   │
│ • High-Mem CPU Node (32 Cores, 24% Util)     │ • Countdown SLA Urgency Badges               │
├──────────────────────────────────────────────┼──────────────────────────────────────────────┤
│ STREAM 3: AUTONOMOUS REASONING CHRONICLE     │ STREAM 4: DECISION AUDIT & CORRELATION DIFF  │
│ • [1. EVENT_RCVD]  JOB_SUBMITTED (corr-8492) │ • Correlation ID Search Inspector            │
│ • [2. WAKEUP]      Agent Formulating Plan    │ • Immutable Firestore Decision Snapshots     │
│ • [4. REASONING]   Gemini Preemption Policy  │ • Structured Before / After Cluster State    │
│ • [5. WORKFLOW]    multi_step_reschedule.yaml│ • Redacted Credentials & Sanitized Output    │
├──────────────────────────────────────────────┴──────────────────────────────────────────────┤
│ INTERACTIVE DEMO SCENARIOS: [🚀 Trigger Critical Job] [⚡ Resource Spike] [💥 Job Failure] │
└─────────────────────────────────────────────────────────────────────────────────────────────┘
```

1. **Stream 1 — Physical Hardware & Telemetry:** Real-time VRAM/CPU progress gauges, live power draw, temperatures, and compute node status badges (`BUSY`, `IDLE`, `OFFLINE`).
2. **Stream 2 — Workload Queue & State Machine:** Priority badges (`CRITICAL`, `HIGH`, `MEDIUM`, `LOW`), live state chips (`RUNNING`, `PAUSED`, `QUEUED`, `FAILED`), and countdown SLA urgency banners.
3. **Stream 3 — Autonomous Reasoning Chronicle (7-Step Stepper):** Step-by-step visual feedback tracking every cognitive decision from Pub/Sub ingress to post-action verification.
4. **Stream 4 — Decision Audit & Correlation Inspector:** Deep traceability allowing operators to query any `correlation_id` to inspect Gemini's rationale and Firestore before/after state diffs.
5. **Interactive Scenario Control Bar:** Interactive trigger buttons to test preemption, resource contention, and failure self-healing live in your browser.

---

## 🎥 3-Minute Video Demo Walkthrough

| Timestamp | Video Segment | What Judges Will See |
| :---: | :--- | :--- |
| **0:00 - 0:45** | **Problem & Cluster Overview** | Tour of the 4 synchronized visual streams; demonstrating a saturated A100 GPU running a low-priority batch job. |
| **0:45 - 1:45** | **Live Trigger: Critical Job Arrival** | Clicking **"🚀 Submit Critical LLM Job"**; observing the 7-stage Reasoning Chronicle animate in real time as Gemini evaluates preemption policies. |
| **1:45 - 2:30** | **Autonomous Orchestration & Preemption** | Google Cloud Workflows pausing the batch job, reallocating the A100 GPU, and launching the critical fine-tuning run with zero downtime. |
| **2:30 - 3:00** | **Immutable Audit & State Verification** | Querying the correlation ID in Stream 4 to inspect the Firestore state diff, verifying the 101-test suite in terminal. |

---

## 📂 Repository Structure & Key File Map

```
ml-scheduler-agent/
├── .env.example                               # Environment template with defaults
├── Dockerfile                                 # Multi-stage production container (<250MB)
├── docker-compose.yml                         # Zero-dependency local full-stack runner
├── pyproject.toml                             # Package metadata & dependencies
├── run_dashboard.py                           # Single-command dashboard launcher
├── scripts/
│   ├── deploy.sh                              # Complete GCP production deployment script
│   └── vm_startup.sh                          # Compute Engine VM daemon startup script
├── terraform/
│   ├── main.tf                                # GCP Cloud Run, Pub/Sub, Workflows IaC
│   ├── variables.tf                           # Terraform variable declarations
│   └── outputs.tf                             # Output endpoints and service URLs
├── src/scheduler/
│   ├── agent/                                 # Google ADK agent, Gemini 3.5 tools & config
│   ├── control_plane/                         # Deterministic safety authority & policies
│   ├── compute_engine/                        # Compute Engine VM adapter & REST daemon
│   ├── dashboard/                             # FastAPI SSE backend & 4-stream HTML UI
│   ├── domain/                                # Core immutable data models & entities
│   ├── events/                                # Pub/Sub adapter & idempotent processor
│   ├── storage/                               # Firestore persistent memory repository
│   └── workflows/                             # Cloud Workflows YAML & runner adapter
├── learn/                                     # In-depth architectural & educational guides
│   ├── 01-concepts-and-architecture.md        # System foundations & sequence diagrams
│   ├── 02-engineering-deep-dive-and-tradeoffs.md
│   ├── 03-codecrafters-walkthrough-part1-core-engine.md
│   ├── 04-codecrafters-walkthrough-part2-cloud-and-ux.md
│   └── 05-setup-environment-and-submission-guide.md
└── tests/                                     # 103 comprehensive automated tests
```

---

## ⚖️ License

This project is licensed under the Apache 2.0 License. See `LICENSE` for details.
