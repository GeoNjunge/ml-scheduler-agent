# Autonomous ML Workload Scheduler
### *Agentic Infrastructure Orchestration via Gemini 3.5 Flash & Google Cloud Platform*

[![GCP Cloud Run](https://img.shields.io/badge/Google_Cloud_Run-Deploys_Serverless-4285F4?logo=google-cloud&logoColor=white)](https://cloud.google.com/run)
[![Google ADK](https://img.shields.io/badge/Google_ADK-Gemini_3.5_Flash-34A853?logo=google&logoColor=white)](https://github.com/google/agent-development-kit)
[![Cloud Firestore](https://img.shields.io/badge/Cloud_Firestore-Audit_Memory-FFCA28?logo=firebase&logoColor=black)](https://cloud.google.com/firestore)
[![Cloud Pub/Sub](https://img.shields.io/badge/Cloud_Pub%2FSub-Event_Ingress-EA4335?logo=google-cloud&logoColor=white)](https://cloud.google.com/pubsub)
[![Cloud Workflows](https://img.shields.io/badge/Cloud_Workflows-Multi--Step_Orchestration-4285F4?logo=google-cloud&logoColor=white)](https://cloud.google.com/workflows)
[![Tests](https://img.shields.io/badge/Tests-101%20Passed%20(100%25)-brightgreen?logo=pytest&logoColor=white)](tests)

---

## 🌟 Overview & Architecture Summary

The **Autonomous ML Workload Scheduler** is an event-driven control plane built with **Google Agent Development Kit (ADK)**, **Gemini 3.5 Flash**, and **Google Cloud Platform (GCP)**. It addresses high-concurrency compute contention, SLA deadline risks, and resource bottlenecks in multi-tenant ML clusters. By combining real-time telemetry perception, dynamic Gemini 3.5 policy evaluation, and deterministic workflow execution, the system automates workload preemption and allocation under strict mathematical invariants.

- 🌐 **Live Cloud Run Service:** [https://ml-scheduler-service-bavufav5ba-uc.a.run.app](https://ml-scheduler-service-bavufav5ba-uc.a.run.app)
- 🖥️ **Observability Dashboard:** `http://localhost:8000`
- 🎬 **Video Walkthrough:** [Demo Video Link](#-video-walkthrough)

---

## 🗺️ System Architecture
```mermaid
graph TD
    %% Styling & Theme Config
    classDef gcpFill fill:#4285F4,stroke:#2b6cb0,stroke-width:1px,color:#fff;
    classDef agentFill fill:#34A853,stroke:#2f855a,stroke-width:1px,color:#fff;
    classDef storageFill fill:#FFCA28,stroke:#d69e2e,stroke-width:1px,color:#000;
    classDef ingressFill fill:#EA4335,stroke:#c53030,stroke-width:1px,color:#fff;
    classDef controlFill fill:#1A73E8,stroke:#1557b0,stroke-width:2px,color:#fff;
    classDef computeFill fill:#202124,stroke:#5f6368,stroke-width:1px,color:#fff;
    classDef uiFill fill:#8AB4F8,stroke:#1a73e8,stroke-width:1px,color:#000;

    subgraph GCP_Cloud_Run ["GCP Cloud Run Service (FastAPI Server • Port 8000)"]
        
        subgraph Event_Layer ["Event Ingress & Decoupling"]
            PubSub["Cloud Pub/Sub<br><code>ml-scheduler-events</code>"]:::ingressFill
            Idempotency["Idempotent Deduplicator<br><i>SHA-256 Cache</i>"]:::gcpFill
        end

        subgraph Reasoning_Engine ["Agentic Control Plane"]
            ADKAgent["Google ADK Agent Runner<br><b>Gemini 3.5 Flash</b>"]:::agentFill
            SafetyPlane["Deterministic Control Plane<br><i>Safety Invariants & Capacity Checks</i>"]:::controlFill
        end

        subgraph Storage_Layer ["Persistence & Audit"]
            Firestore["Cloud Firestore Native<br><i>Sanitizer & Decision Repository</i>"]:::storageFill
        end

        subgraph Workflow_Layer ["Orchestration"]
            Workflows["Cloud Workflows Engine<br><i>Atomic Reschedule Pipelines</i>"]:::gcpFill
        end

        subgraph Observability ["Multimodal Engine"]
            SSE["Server-Sent Events (SSE) Engine<br><code>/api/streams/telemetry</code>"]:::uiFill
        end

        subgraph Compute_Targets ["Cluster Execution Targets"]
            Simulator["In-Memory Simulator<br><i>Microsecond Execution</i>"]:::computeFill
            GCE_VM["Compute Engine VMs<br><i>Workload Daemon (/opt/ml-sched)</i>"]:::computeFill
        end

    end

    subgraph UI_Dashboard ["Observability Dashboard (Browser UI)"]
        Stream1["Stream 1: Hardware Gauges"]:::uiFill
        Stream2["Stream 2: Queue State Machine"]:::uiFill
        Stream3["Stream 3: 7-Step Chronicle"]:::uiFill
        Stream4["Stream 4: Decision Audit Diffs"]:::uiFill
    end

    %% Flow Connections
    PubSub -->|Telemetry / Events| Idempotency
    Idempotency -->|Validated Payload| ADKAgent
    ADKAgent -->|Reason & Plan| SafetyPlane
    SafetyPlane -->|Validated Action| Workflows
    Workflows -->|Persist Audit Record| Firestore
    
    Workflows -->|Mutate State| Simulator
    Workflows -->|HTTP REST/Daemon| GCE_VM

    Simulator -->|State Updates| SSE
    GCE_VM -->|VM Metrics| SSE
    Firestore -->|Audit Records| SSE

    SSE --> Stream1
    SSE --> Stream2
    SSE --> Stream3
    SSE --> Stream4
```

## 🏛️ System Core Capabilities & Design Principles

### 1. Operational Automation & Closed-Loop Control
The scheduler functions as an autonomous control plane that actively manages compute queues without manual operator intervention:
- **Continuous Ingress:** Listens to cluster telemetry (VRAM, CPU load, power draw, temperature, training loss) over Google Cloud Pub/Sub.
- **Automated Contention Resolution:** When high-priority or SLA-critical workloads arrive in a saturated cluster, Gemini 3.5 Flash evaluates preemption policies and initiates targeted workflow execution to free required compute nodes.
- **Target-Agnostic Infrastructure Adapter:** Abstract `ClusterBackend` interfaces execute operations seamlessly against both local in-memory simulation environments and real Google Compute Engine instances running workload daemons.

### 2. Architectural Discipline & State Isolation
- **Event-Driven Pub/Sub Ingress:** Telemetry ingestion is decoupled from execution loops via Google Cloud Pub/Sub (`ml-scheduler-events`), incorporating windowed SHA-256 deduplication and exponential backoff.
- **Persistence & Auditability (Repository Pattern):** State and decision logs are persisted to Cloud Firestore Native under `/jobs`, `/resources`, `/events`, `/decisions`, and `/executions`. A strict sanitizer automatically redacts API keys and access tokens prior to storage.
- **Deterministic Safety Authority:** Reasoning outputs from Gemini are isolated from execution primitives. Every action must be validated by the **Deterministic Scheduler Control Plane**, which enforces node capacity and state transition bounds:
  $$\sum \text{allocated\_gpu} \le \text{node\_capacity\_gpu} \quad \text{and} \quad \sum \text{allocated\_cpu} \le \text{node\_capacity\_cpu}$$
- **Atomic Workflows:** Multi-step reschedule and recovery pipelines are orchestrated declaratively via Google Cloud Workflows, providing atomic rollback capabilities if an action step fails.

### 3. The 7-Step Operational Trace
Every cluster action follows a structured execution cycle visible in both log traces and the dashboard UI:


```

┌────────────────────────────────────────────────────────────────────────────────────────────────┐
│                                THE 7-STEP REASONING LOOP                                       │
│                                                                                                │
│  [1. EVENT_RECEIVED]    → Pub/Sub ingress with payload verification & correlation mapping.      │
│  [2. AGENT_WAKEUP]      → Google ADK agent runner awakened with runtime context.                 │
│  [3. INSPECTING_CLUSTER]→ Query VRAM, CPU utilization, and pending queue SLA metrics.            │
│  [4. GEMINI_REASONING]  → Policy evaluation & preemption candidate selection via Gemini 3.5.   │
│  [5. WORKFLOW_TRIGGERED]→ Multi-step Cloud Workflows pipeline dispatched.                      │
│  [6. ACTION_EXECUTED]   → State mutations applied to cluster nodes or VM daemons.              │
│  [7. STATE_VERIFIED]    → Post-action mathematical verification of state invariants.            │
└────────────────────────────────────────────────────────────────────────────────────────────────┘

```

---

## 📊 Multimodal Dashboard Architecture

The frontend dashboard provides real-time visibility into cluster operations via four Server-Sent Events (SSE) data streams:

1. **Hardware Telemetry Stream:** Live per-node visual gauges for VRAM, CPU allocation, power draw, and thermal metrics across A100, T4, and HighMem CPU nodes.
2. **Workload Queue Stream:** Live state visualizers tracking running, paused, and queued workloads alongside SLA deadline monitors.
3. **Autonomous Reasoning Chronicle:** Real-time step-by-step progress through the 7-stage execution cycle.
4. **Decision Audit & State Diff Inspector:** Immutable audit records exposing Gemini reasoning rationale, target parameters, and structured before/after cluster state diffs by correlation ID.

---

## 🚦 Quickstart & Deployment

### Local Development (Zero-Cost Simulator)
Runs locally using synthetic telemetry and in-memory state:

```bash
# 1. Clone repository & set up environment
git clone [https://github.com/GeoNjunge/ml-scheduler-agent.git](https://github.com/GeoNjunge/ml-scheduler-agent.git)
cd ml-scheduler-agent

python3 -m venv .venv
source .venv/bin/activate
pip install -e .

# 2. Launch local dashboard & scheduler service
python run_dashboard.py

```

Access the local interface at `http://localhost:8000`.

### Containerized Environment

```bash
docker compose up --build

```

### Google Cloud Platform Production Deployment

Deploys Cloud Run, Firestore, Pub/Sub topics, Cloud Workflows, and VM daemons via automated shell scripts and Terraform:

```bash
export GCP_PROJECT_ID="your-gcp-project-id"
export GCP_REGION="us-central1"
export GEMINI_API_KEY="your-gemini-api-key"

chmod +x scripts/deploy.sh
./scripts/deploy.sh

```

---

## 🧪 Verification & Test Suite

The project includes an automated suite validating system invariants, pub/sub deduplication, agent initialization, and state transitions:

```bash
pytest -v

```

```text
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

## 📁 Project Structure

```
ml-scheduler-agent/
├── Dockerfile                  # Multi-stage production container definition
├── docker-compose.yml          # Containerized local runner
├── pyproject.toml              # Dependencies and project metadata
├── run_dashboard.py            # Local dashboard launcher
├── scripts/                    # GCP deployment and startup scripts
├── terraform/                  # Infrastructure as Code (Cloud Run, Pub/Sub, Workflows)
├── src/scheduler/
│   ├── agent/                  # Google ADK agent & Gemini 3.5 tool implementations
│   ├── control_plane/          # Deterministic safety authority & scheduling policies
│   ├── compute_engine/         # GCE VM adapter & REST daemon communication
│   ├── dashboard/              # FastAPI SSE server & dashboard interface
│   ├── domain/                 # State entities & domain models
│   ├── events/                 # Pub/Sub event subscriber & idempotency handler
│   ├── storage/                # Firestore repository abstraction & safety sanitizers
│   └── workflows/              # Google Cloud Workflows YAML specifications
└── tests/                      # Automated unit, integration, and invariant tests

```

---

## ⚖️ License

Distributed under the Apache 2.0 License. See `LICENSE` for details.


