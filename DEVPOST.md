# Devpost Submission: Autonomous ML Workload Scheduler

**Agentic Infrastructure Orchestration via Gemini & Google Cloud Platform**

*Target Category:* **Best Multimodal UX ($5,000 Cash + $1,000 GCP Credits)**

---

## 💡 Inspiration

Modern ML infrastructure teams face a costly paradox: GPUs sit underutilized due to static scheduling or become bottlenecked when high-priority fine-tuning workloads arrive unexpectedly. Traditional cluster schedulers (e.g. Slurm, Kubernetes default scheduler) rely on rigid FIFO queues or static quotas that lack situational intelligence. When a critical LLM training run arrives with a tight SLA or a node experiences unexpected hardware thermal throttling, engineers are forced to manually diagnose telemetry, pause lower-priority batch jobs, rebalance workloads, and hope no state invariants are breached.

We asked: **What if an autonomous AI agent, powered by Gemini and the Google Agent Development Kit (ADK), could act as a 24/7 autonomous SRE and ML cluster scheduler—reasoning over real-time hardware telemetry, orchestrating multi-step preemption workflows, and ensuring zero violation of safety constraints?**

That vision led to the **Autonomous ML Workload Scheduler**.

---

## ⚙️ What It Does

The **Autonomous ML Workload Scheduler** is a self-driving cluster control plane and multimodal observability engine. It monitors ML compute clusters, processes asynchronous workload events via Cloud Pub/Sub, uses Gemini for context-aware scheduling decisions, and executes multi-step state transitions through Google Cloud Workflows—all backed by an immutable deterministic safety control plane.

### Key Capabilities:
1. **Intelligent Autonomous Preemption:** When a critical deadline-sensitive LLM job arrives, the agent evaluates SLA urgency, inspects GPU compute capabilities, and autonomously preempts lower-priority batch embeddings while preserving job checkpoints.
2. **Deterministic Safety Control Plane:** A strict architectural separation guarantees that Gemini and external actors **never directly mutate cluster state or execute shell commands**. All actions pass through typed validation tools that enforce mathematical capacity constraints, priority ordering, and state machine invariants.
3. **Declarative Cloud Workflows Orchestration:** Multi-step operations (`validate` → `evaluate compatibility` → `pause conflicting` → `allocate resource` → `start target` → `verify invariants` → `persist audit`) are orchestrated via Google Cloud Workflows YAML pipelines with automatic step-level error handling.
4. **Target-Agnostic Backend Interface:** Seamlessly switches between an ultra-fast in-memory simulator and real **Google Cloud Compute Engine VMs** running a dedicated Python workload daemon (`/opt/ml-scheduler/daemon.py`) with zero changes to the control plane.
5. **Multimodal 4-Stream Observability Dashboard:** A real-time cyberpunk-styled single-page UI built for high-stakes operational visibility, delivering four synchronized visual data streams and interactive scenario triggers.

---

## 🖥️ Target Prize Category: Best Multimodal UX

Our dashboard is built specifically for high-speed operational clarity and multimodal synchronization during live cluster incidents:

- **Stream 1 — Physical Hardware & Telemetry:** Dynamic gauges for GPU VRAM, CPU cores, and memory capacity, alongside node status badges (`BUSY`, `IDLE`, `OFFLINE`), temperatures, and live power draw.
- **Stream 2 — Workload Queue & State Machine:** Live visual status chips (`RUNNING`, `PAUSED`, `QUEUED`, `COMPLETED`, `FAILED`) with pulsing critical priority badges and countdown SLA urgency banners.
- **Stream 3 — Autonomous Reasoning Chronicle (7-Stage Stepper):** Live step-by-step visibility into the agent's internal cognitive pipeline:
  `[1. EVENT_RECEIVED] → [2. AGENT_WAKEUP] → [3. INSPECTING_CLUSTER] → [4. GEMINI_REASONING] → [5. WORKFLOW_TRIGGERED] → [6. ACTION_EXECUTED] → [7. STATE_VERIFIED]`.
- **Stream 4 — Decision Audit & Correlation Inspector:** Deep traceability allowing operators to query any `correlation_id`, inspecting Gemini's rationale, workflow step traces, and Firestore before/after cluster state diffs.
- **Interactive Scenario Control Bar:** Live interactive buttons allowing judges to trigger critical job submissions, thermal resource spikes, or worker node failures, watching the autonomous system adapt and recover in real time.

---

## 🏗️ How We Built It

We built the system from the ground up using a modern Google Cloud Platform and Python architecture:

```
                                  GCP Cloud Run Service
                             (FastAPI Dashboard • Port 8000)
                                            │
        ┌───────────────────┬───────────────┴───────────────┬───────────────────┐
        │                   │                               │                   │
        ▼                   ▼                               ▼                   ▼
┌───────────────┐   ┌───────────────┐               ┌───────────────┐   ┌───────────────┐
│ Cloud Pub/Sub │   │  Google ADK   │               │Cloud Workflows│   │Cloud Firestore│
│ Ingress Queue │   │ Agent+Gemini  │               │ Orchestration │   │ Audit Memory  │
└───────┬───────┘   └───────┬───────┘               └───────┬───────┘   └───────┬───────┘
        │                   │                               │                   │
        └───────────────────┴───────────────┬───────────────┴───────────────────┘
                                            │
                                            ▼
                        ┌───────────────────────────────────────┐
                        │ Deterministic Scheduler Control Plane │
                        │      (Single Source of Truth)         │
                        └───────────────────┬───────────────────┘
                                            │
                                ┌───────────┴───────────┐
                                ▼                       ▼
                      ┌───────────────────┐   ┌───────────────────┐
                      │ Cluster Simulator │   │ Compute Engine VM │
                      │  (Local Engine)   │   │  Workload Daemon  │
                      └───────────────────┘   └───────────────────┘
```

- **Google Cloud Run:** Hosts the containerized FastAPI web application and Server-Sent Events (SSE) streaming engine (<250MB image, non-root user execution).
- **Google Agent Development Kit (ADK) & Gemini 2.0:** Provides structured reasoning, tool orchestration, and decision formulation.
- **Google Cloud Pub/Sub:** Serves as the asynchronous event bus with idempotency deduplication and exponential retry backoff.
- **Google Cloud Workflows:** Executes declarative multi-step rescheduling and failure-recovery pipelines.
- **Google Cloud Firestore:** Stores persistent cluster state snapshots, workload history, and immutable decision audit logs with automatic credential sanitization.
- **Google Cloud Compute Engine:** Powers real workload execution through a lightweight daemon managing subprocesses and training telemetry.
- **Terraform & Shell IaC:** Fully reproducible infrastructure provisioning scripts (`terraform/` and `scripts/deploy.sh`).

---

## 🛡️ Strict Safety Invariants & Challenges Overcome

1. **Safety Boundary Enforcement:**
   *Challenge:* LLMs can hallucinate parameters or suggest invalid state transitions (e.g. attempting to resume a completed job, or allocating more VRAM than physically exists).
   *Solution:* We enforced a strict unidirectional safety architecture. Gemini can only invoke typed ADK tools that route to the Deterministic Scheduler. The scheduler mathematically verifies capacity, node compatibility, and state machine validity before applying any mutation.
2. **Asynchronous Race-Condition Prevention:**
   *Challenge:* Multiple high-frequency Pub/Sub events could cause conflicting scheduling decisions.
   *Solution:* Implemented an idempotent event processing layer with event deduplication hashes, thread-safe memory locks, and correlation-tracked Cloud Workflows.
3. **Zero-Leakage Audit Memory:**
   *Challenge:* Persisting raw runtime state in Firestore risks accidentally storing environment variables or Gemini API keys.
   *Solution:* Implemented a recursive credential safety sanitizer that strips sensitive tokens and secrets before writing to storage.

---

## 🏆 Accomplishments We're Proud Of

- **99 Automated Tests with 100% Pass Rate:** Complete test coverage spanning unit tests, simulator invariants, ADK tools, Pub/Sub pipelines, Firestore adapters, Cloud Workflows runners, Compute Engine VM daemons, dashboard APIs, and E2E Cloud Run deployments.
- **True Multi-Stage Cold-Start Optimization:** Multi-stage Docker image under 250MB with instant startup responsiveness.
- **Unified 4-Stream UX:** Delivering a cohesive visual experience that merges hardware telemetry, state machines, LLM reasoning, and audit logging into a single synchronized view.

---

## 🔮 What's Next

- **Dynamic GKE & Cloud TPU Node Autoscaling:** Extending the Compute Engine adapter to dynamically spin up preemptible TPU v5e/v6e slices on demand.
- **Reinforcement Learning from Scheduler Decisions:** Training lightweight reward models on historical Firestore audit records to continually refine Gemini's preemption policies.
- **Multi-Region Bursting:** Enabling cross-region workload migration when local GPU clusters experience regional capacity exhaustion.
