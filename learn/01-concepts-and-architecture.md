# 01. Concepts & Architecture

> **Target Audience:** Developers, DevOps engineers, and technical leaders new to AI agent architectures who want a clear, comprehensive understanding of how the Autonomous ML Workload Scheduler works and why it was built.

---

## 1. Executive Summary

### The Problem: High-Performance GPU/CPU Cluster Bottlenecks
Modern machine learning (ML) infrastructure operates under extreme resource constraints:
- **Costly Hardware Idleness:** High-end accelerators (NVIDIA A100/H100 GPUs, Google Cloud TPUs) cost thousands of dollars per month per node. Leaving them idle or running low-value background tasks when urgent tasks arrive wastes significant financial and compute budgets.
- **Unpredictable High-Priority Workloads:** Critical workloads (such as urgent LoRA fine-tuning, real-time safety evaluations, or production model rollback retraining) frequently arrive without prior notice and must meet strict Service Level Agreements (SLAs).
- **Static Scheduler Limitations:** Traditional cluster schedulers (such as Slurm, Kubernetes Default Scheduler, or basic cron queues) rely on rigid FIFO queues, static quotas, or manual priority overrides. When resource contention occurs, static systems either reject incoming jobs or wait indefinitely for long-running batch jobs to complete.
- **Operational Burden:** System Reliability Engineers (SREs) and ML Platform engineers are forced to manually diagnose cluster telemetry, identify candidates for preemption, pause batch processes, reallocate GPU slices, and hope no data corruption occurs.

### The Solution: Autonomous ML Workload Scheduler
The **Autonomous ML Workload Scheduler** is a self-driving cluster control plane and multimodal observability system powered by **Gemini 2.0** and the **Google Agent Development Kit (ADK)**. 

It autonomously perceives cluster state and incoming workload events, evaluates complex multi-variable trade-offs (e.g., job priority, approaching deadlines, GPU VRAM requirements, and thermal telemetry), formulates safe preemption strategies, and executes state changes through **Google Cloud Workflows**—all while enforcing a **strictly deterministic safety boundary** where the AI agent is never permitted to execute arbitrary code or bypass cluster invariants.

---

## 2. Fundamentals of Agentic Systems

### What Makes a System "Agentic"?
In classic software engineering, automation is typically rule-based or algorithmic:
$$\text{Input} \longrightarrow \text{If-Else Rules / Static Heuristic} \longrightarrow \text{Output}$$

In contrast, an **Agentic AI System** possesses autonomy, contextual reasoning, and closed-loop feedback:

```
                  ┌──────────────────────────────┐
                  │          PERCEPTION          │
                  │  (Events, Telemetry, Queue)  │
                  └──────────────┬───────────────┘
                                 │
                                 ▼
                  ┌──────────────────────────────┐
                  │          REASONING           │
                  │  (Gemini + Policy Evaluation)│
                  └──────────────┬───────────────┘
                                 │
                                 ▼
                  ┌──────────────────────────────┐
                  │            ACTION            │
                  │ (Cloud Workflows Orchestrator)│
                  └──────────────┬───────────────┘
                                 │
                                 ▼
                  ┌──────────────────────────────┐
                  │         VERIFICATION         │
                  │ (Deterministic Control Plane)│
                  └──────────────┬───────────────┘
                                 │
                                 └──── Loop back to Perception
```

1. **Perception (Observe):** The system continuously ingests real-time signals—asynchronous job submission events, worker node health telemetry (CPU/GPU utilization, VRAM, temperature), and queue backlogs.
2. **Reasoning (Orient & Decide):** An LLM agent (Gemini via Google ADK) examines the situation holistically. It asks: *Which running jobs can be safely checkpointed and paused? Does the incoming job's SLA urgency justify preempting a running batch workload? Which node minimizes memory fragmentation?*
3. **Action (Act):** The agent does not blindly run shell commands. Instead, it dispatches structured, declarative workflows that execute multi-step operations (e.g. validate $\to$ pause $\to$ allocate $\to$ start).
4. **Verification (Audit & Adapt):** After execution, the system formally verifies mathematical invariants (e.g., $\sum \text{allocated VRAM} \le \text{node capacity}$, zero orphaned processes) and records an immutable audit log to memory.

### Comparison: Static Schedulers vs. AI Agents

| Dimension | Traditional Static Schedulers (Slurm / K8s default) | Autonomous ML Agent Scheduler |
| :--- | :--- | :--- |
| **Decision Logic** | Rigid rules, static priority weights, FIFO queues | Context-aware reasoning considering deadlines, model sizes, and hardware health |
| **Handling Contention** | Queues jobs until capacity frees up; causes SLA misses | Proactively evaluates preemption candidates, pauses low-priority jobs, and schedules urgent runs |
| **Multi-Step Execution** | Single-step allocation or hard failure | Multi-step orchestrated workflows with atomic rollback and safety validation |
| **Adaptability** | Requires manual configuration updates and engineer alerts | Autonomously responds to hardware thermal spikes, job failures, and deadline crunches |
| **Auditability** | Text log files scattered across nodes | Structured Firestore audit memory tracing trigger event, LLM rationale, and before/after diffs |

---

## 3. System Architecture Blueprint

Below is the complete architectural data flow of the Autonomous ML Workload Scheduler:

```
 ┌─────────────────────────────────────────────────────────────────────────────┐
 │                         EXTERNAL / CLUSTER EVENTS                           │
 │        (JOB_SUBMITTED, JOB_FAILED, RESOURCE_SPIKE, DEADLINE_APPROACHING)    │
 └──────────────────────────────────────┬──────────────────────────────────────┘
                                        │
                                        ▼
 ┌─────────────────────────────────────────────────────────────────────────────┐
 │                      CLOUD PUB/SUB EVENT TRANSPORT                          │
 │         (Topic: ml-scheduler-events  •  Subscription: events-sub)           │
 └──────────────────────────────────────┬──────────────────────────────────────┘
                                        │
                                        ▼
 ┌─────────────────────────────────────────────────────────────────────────────┐
 │                     IDEMPOTENT EVENT PROCESSOR                              │
 │   • Deduplication Window Cache       • Exponential Backoff & Retry Logic    │
 │   • Correlation ID Propagation       • Typed Event Envelope Validation      │
 └──────────────────────────────────────┬──────────────────────────────────────┘
                                        │
                                        ▼
 ┌─────────────────────────────────────────────────────────────────────────────┐
 │                     GOOGLE ADK AGENT & GEMINI 2.0                           │
 │   • Prompt & Goal Formulation        • ADK Typed Tool Invocation            │
 │   • Multi-Factor Policy Reasoning    • Rescheduling / Preemption Decision   │
 └──────────┬───────────────────────────┬───────────────────────────┬──────────┘
            │                           │                           │
            ▼                           ▼                           ▼
 ┌──────────────────────┐    ┌──────────────────────┐    ┌─────────────────────┐
 │ Deterministic Control│    │   Cloud Workflows    │    │  Firestore Storage  │
 │ Plane (Safety Auth)  │    │ Orchestration Engine │    │  Repository Layer   │
 │ • Capacity Checks    │    │ • validate_params    │    │ • /jobs             │
 │ • State Machine Rules│    │ • pause_conflicting  │    │ • /resources        │
 │ • Mathematical Invars│    │ • allocate_node      │    │ • /decisions (Audit)│
 │ • Preemption Policy  │    │ • start_workload     │    │ • /events (Trace)   │
 └──────────┬───────────┘    │ • verify_state       │    └─────────────────────┘
            │                └──────────┬───────────┘
            ▼                           ▼
 ┌─────────────────────────────────────────────────────────────────────────────┐
 │                     CLUSTER BACKEND PROTOCOL ADAPTER                        │
 │           (Unified Abstract Interface: ClusterBackend Protocol)             │
 └──────────────────────┬───────────────────────────────┬──────────────────────┘
                        │                               │
                        ▼                               ▼
       ┌─────────────────────────────────┐   ┌─────────────────────────────────┐
       │     In-Memory Simulator         │   │   Compute Engine VM Adapter     │
       │ • Fast deterministic mock       │   │ • Real GCE VM Instance Target   │
       │ • Unit & integration test engine│   │ • REST Daemon (/opt/ml-sched/)  │
       │ • Synthetic training curves     │   │ • Subprocess & OS Signals       │
       └─────────────────────────────────┘   └─────────────────────────────────┘
                        │                               │
                        └───────────────┬───────────────┘
                                        │
                                        ▼
 ┌─────────────────────────────────────────────────────────────────────────────┐
 │            OBSERVABILITY DASHBOARD & MULTIMODAL UX ENGINE                   │
 │                (FastAPI Service on Cloud Run • Port 8000)                   │
 │                                                                             │
 │  ┌───────────────────────────┐         ┌───────────────────────────┐        │
 │  │ Stream 1: Hardware & Nodes│         │ Stream 2: Workload Queues │        │
 │  │ GPU/CPU/RAM Gauges, Temp  │         │ Priority Chips, Status    │        │
 │  ├───────────────────────────┤         ├───────────────────────────┤        │
 │  │ Stream 3: Reasoning Trace │         │ Stream 4: Decision Audit  │        │
 │  │ 7-Stage Chronicle Stepper │         │ Firestore Diffs, Search   │        │
 │  └───────────────────────────┘         └───────────────────────────┘        │
 └─────────────────────────────────────────────────────────────────────────────┘
```

---

### Sequence Diagram A: High-Priority Job Reschedule Flow

The sequence diagram below traces how an asynchronous high-priority workload submission triggers an end-to-end cognitive reasoning, safety validation, multi-step orchestration, and real-time dashboard update:

```
Pub/Sub Ingress      Idempotent Processor   ADK Agent (Gemini)   Control Plane (Auth)  Cloud Workflows   Backend (VM/Sim)  Firestore Memory   SSE Dashboard
      │                       │                     │                     │                   │                 │                 │                 │
      │── 1. JOB_SUBMITTED ──>│                     │                     │                   │                 │                 │                 │
      │   (corr-1234, CRIT)   │                     │                     │                   │                 │                 │                 │
      │                       │── 2. Deduplicate ──>│                     │                   │                 │                 │                 │
      │                       │   (Window Hash Check)                     │                   │                 │                 │                 │
      │                       │                     │                     │                   │                 │                 │── Stage 1 ────->│
      │                       │                     │── 3. Wakeup Agent ─>│                   │                 │                 │   [EVENT_RCVD]  │
      │                       │                     │                     │                   │                 │                 │                 │
      │                       │                     │── 4. inspect_state >│                   │                 │                 │── Stage 3 ────->│
      │                       │                     │<─ cluster status ───│                   │                 │                 │   [INSPECTING]  │
      │                       │                     │                     │                   │                 │                 │                 │
      │                       │                     │── 5. Reason & Plan  │                   │                 │                 │── Stage 4 ────->│
      │                       │                     │   (Preempt Batch)   │                   │                 │                 │   [REASONING]   │
      │                       │                     │                     │                   │                 │                 │                 │
      │                       │                     │── 6. Execute Workflow ─────────────────>│                 │                 │── Stage 5 ────->│
      │                       │                     │   (multi-step-reschedule)               │                 │                 │   [WORKFLOW]    │
      │                       │                     │                     │                   │                 │                 │                 │
      │                       │                     │                     │<─ 7. Validate ────│                 │                 │                 │
      │                       │                     │                     │   (Safety Check)  │                 │                 │                 │
      │                       │                     │                     │── 8. Approved ───>│                 │                 │                 │
      │                       │                     │                     │                   │── 9. pause_job ─>│                │                 │
      │                       │                     │                     │                   │   (SIGSTOP/evict)│                │                 │
      │                       │                     │                     │                   │── 10. start_job >│                │                 │
      │                       │                     │                     │                   │   (Alloc GPU)   │                 │                 │
      │                       │                     │                     │                   │                 │                 │── Stage 6 ────->│
      │                       │                     │                     │                   │                 │                 │   [EXECUTED]    │
      │                       │                     │                     │                   │                 │                 │                 │
      │                       │                     │                     │<─ 11. verify ─────│                 │                 │                 │
      │                       │                     │                     │   (Invariants OK) │                 │                 │                 │
      │                       │                     │                     │                   │── 12. Record Decision ───────────>│── Stage 7 ────->│
      │                       │                     │                     │                   │   (Audit Snapshot & Diff)         │   [VERIFIED]    │
      │                       │                     │                     │                   │                 │                 │                 │
      │                       │                     │<─ 13. Result ───────────────────────────│                 │                 │── Push SSE ────>│
      │                       │                     │   (Success Status)                      │                 │                 │   (All 4 Streams│
      │                       │                     │                     │                   │                 │                 │    Updated)     │
```

---

### Sequence Diagram B: Audit & Telemetry Inspection Loop

The sequence diagram below traces how live hardware telemetry and historical decision audit diffs are fetched and synchronized to the browser console:

```
Operator / Browser UI        FastAPI Dashboard (Cloud Run)        Backend Adapter (VM / Sim)        Firestore Memory
        │                                  │                                  │                            │
        │── 1. Connect EventSource ───────>│                                  │                            │
        │   (/api/v1/stream/events)        │                                  │                            │
        │                                  │── 2. Poll Node Telemetry ───────>│                            │
        │                                  │   (VRAM, CPU, Loss, Temp)        │                            │
        │                                  │<─ 3. Telemetry Stream ───────────│                            │
        │                                  │                                  │                            │
        │<─ 4. Stream 1 & 2 SSE Update ────│                                  │                            │
        │   (Hardware Gauges & Workloads)  │                                  │                            │
        │                                  │                                  │                            │
        │── 5. Query Audit by Correlation >│                                  │                            │
        │   (/api/v1/decisions?corr=123)   │                                  │                            │
        │                                  │── 6. Fetch Immutable Record ─────────────────────────────────>│
        │                                  │   (Trigger, Reason, Diff)                                     │
        │                                  │<─ 7. Return Sanitized Audit Doc ──────────────────────────────│
        │                                  │                                  │                            │
        │<─ 8. Stream 4 UI Render ─────────│                                  │                            │
        │   (Before/After Cluster Diffs)   │                                  │                            │
```

---

## 4. Component-by-Component Breakdown

### a. Google Agent Development Kit (ADK) & Gemini 2.0
- **Role:** The high-level cognitive engine of the system. Analyzes cluster state, prioritizes workloads based on SLAs, and decides what strategic action to execute.
- **Inputs:** Natural language system instructions, cluster state representations, workload queue snapshots, and event context details.
- **Outputs:** Structured tool call invocations (e.g. `get_cluster_state`, `get_valid_actions`, `execute_reschedule_workflow`) and human-readable reasoning rationale.
- **Safety Invariant:** Gemini is completely decoupled from direct OS execution. It can only call strongly-typed ADK tools registered with the deterministic control plane.

### b. Deterministic Safety & Validation Layer (Single Source of Truth)
- **Role:** The immutable authority on cluster state and safety rules. Validates whether any action requested by an external actor or LLM is legally allowed before it is applied.
- **Inputs:** Requested action parameters (e.g. `start_job(job_id, resource_id)`).
- **Outputs:** `ActionResult` indicating success or failure, reason codes, and state snapshots.
- **Core Guardrails:**
  - **State Machine Invariants:** Enforces valid transitions (`QUEUED` $\to$ `RUNNING`, `RUNNING` $\to$ `PAUSED`, etc.). Rejects illegal transitions (e.g., resuming a completed job).
  - **Capacity Conservation:** Ensures $\sum \text{allocated} \le \text{capacity}$ for GPU count, VRAM, and CPU cores.
  - **Preemption Constraints:** Prevents preemption of jobs with higher or equal priority, or jobs protected by minimum runtime guarantees.

### c. Google Cloud Workflows Orchestration Layer
- **Role:** Orchestrates multi-step operational state transitions declaratively using YAML specifications.
- **Inputs:** Workflow name (`multi-step-reschedule`, `failure-recovery`) and JSON execution parameters.
- **Outputs:** `WorkflowExecutionResult` containing individual step execution records, timestamps, and final verification status.
- **Benefits:** If step 3 (pause conflicting job) fails, the workflow engine automatically halts before step 4 (allocate resource), preventing partial or corrupted cluster state.

### d. Pluggable Backend Adapters (`ClusterBackend` Protocol)
- **Role:** Decouples the decision and control plane from physical execution targets.
- **Supported Backends:**
  1. **`ClusterSimulator`:** An in-memory engine for deterministic unit testing, scenario simulation, and synthetic training loss generation.
  2. **`ComputeEngineAdapter`:** Connects to a real Google Cloud Compute Engine VM running the lightweight `/opt/ml-scheduler/daemon.py` service.
- **Switching Mechanism:** Switching between local simulation and a real Cloud VM requires only setting the environment variable `WORKLOAD_BACKEND=simulator` or `WORKLOAD_BACKEND=gcp_vm` with **zero code modifications**.

### e. Cloud Pub/Sub & Idempotent Event Processor
- **Role:** The asynchronous ingress transport for all system events (`JOB_SUBMITTED`, `JOB_FAILED`, `RESOURCE_SPIKE`, `DEADLINE_APPROACHING`).
- **Inputs:** JSON event messages published to topic `ml-scheduler-events`.
- **Outputs:** Validated, deduplicated `AsyncEvent` objects routed to the agent.
- **Reliability:** Employs a sliding-window deduplication cache and exponential retry backoff to guarantee idempotency and prevent duplicate execution during network retries.

### f. Firestore Persistent Memory Repository
- **Role:** The durable audit repository and state memory.
- **Stored Collections:**
  - `/jobs/{id}`: Workload metadata, priorities, and SLA deadlines.
  - `/resources/{id}`: Node specifications and allocation status.
  - `/events/{id}`: Audit log of all ingested Pub/Sub events.
  - `/decisions/{id}`: Immutable records of agent decisions, tool arguments, before/after cluster diffs, and reasoning summaries.
- **Security:** Incorporates a recursive credential sanitizer that strips API keys and secrets before persistence.

### g. Real-Time Observability Dashboard (4-Stream Multimodal UX)
- **Role:** Single-page real-time monitoring and incident response console designed for the hackathon's "Best Multimodal UX" category.
- **Architecture:** Built on FastAPI with Server-Sent Events (SSE) streaming state changes with sub-second latency.
- **Visual Streams:**
  1. *Physical Cluster & Hardware Telemetry:* Dynamic GPU/CPU/Memory progress bars, node status badges, and temperature/power metrics.
  2. *Workload Queue & State Machine:* Visual status chips (`RUNNING`, `PAUSED`, `QUEUED`, `COMPLETED`, `FAILED`) with SLA countdown warnings.
  3. *Live Agent Reasoning Chronicle:* 7-stage interactive visual stepper showing real-time agent cognition from Pub/Sub ingress to state verification.
  4. *Decision Audit & Correlation Inspector:* Searchable timeline of historical decisions with before/after state diffs.
- **Demo Control Bar:** Interactive trigger buttons (`Submit Critical LLM Job`, `Simulate Resource Spike`, `Simulate Job Failure`, `Reset Cluster State`) for live demonstrations.

---

## 5. Summary of Key Invariants

1. **Safety Over Autonomy:** If Gemini proposes an invalid action (e.g., allocating a non-existent GPU), the deterministic control plane rejects the request with an explicit error code.
2. **Correlation Traceability:** Every event, tool call, workflow execution, decision audit, and dashboard card carries a shared `correlation_id` for end-to-end auditability.
3. **Zero Secret Leakage:** All secrets, authentication tokens, and API keys are automatically redacted in both API responses and persistent database documents.
