# 02. Engineering Deep Dive & System Trade-Offs

> **Target Audience:** Systems Architects, HPC Engineers, and Distributed Systems Practitioners who want to understand the architectural design decisions, failure modes, trade-offs, and invariants underlying the Autonomous ML Workload Scheduler.

---

## 1. Agentic Architecture Trade-Offs

Building autonomous systems for high-stakes infrastructure requires careful balance between AI flexibility and deterministic safety guarantees. Below are the three foundational architectural trade-offs made in this system.

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                           AGENTIC ARCHITECTURE SPECTRUM                         │
│                                                                                 │
│   UNCONSTRAINED AI                                    STRICT SAFETY SEPARATION  │
│  ┌───────────────────────┐                           ┌────────────────────────┐ │
│  │ Direct Shell / Python │   [High Risk of Halluc.]  │  LLM: Proposes Strategy│ │
│  │ Execution by LLM      │ ────────────────────────> │  Control Plane: Guard  │ │
│  │ (e.g. raw bash tool)  │                           │  Workflows: Order Steps│ │
│  └───────────────────────┘                           └────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────────┘
```

### Trade-Off 1: Direct Tool Mutation vs. Decoupled Cloud Workflows Execution

#### The Naive Pattern (Direct Tool Mutation)
In many early agent implementations, an LLM is given tools that immediately mutate state:
$$\text{LLM Call} \longrightarrow \text{tool\_pause\_job}(A) \longrightarrow \text{tool\_start\_job}(B)$$

*Failure Mode:* If `tool_pause_job(A)` succeeds, but the LLM hallucinates an invalid parameter on the subsequent call to `tool_start_job(B)`, the cluster is left in a broken, half-executed state (Job A is paused, but Job B never starts). Furthermore, LLM network timeouts during step 2 leave the cluster in a non-deterministic state.

#### Our Approach: Declarative Multi-Step Workflows
Instead of executing atomic state mutations one-by-one, the agent formulates an intentional strategy and invokes an orchestrated **Google Cloud Workflow**:
$$\text{LLM Reasoning} \longrightarrow \text{execute\_workflow}("multi\text{-}step\text{-}reschedule", \{\text{target}: B, \text{preempt}: A\}) \longrightarrow \text{Cloud Workflows Engine}$$

*Benefits:*
1. **Atomic Step Sequencing:** The workflow engine enforces strict order: `validate` $\to$ `pause` $\to$ `allocate` $\to$ `start` $\to$ `verify` $\to$ `record`.
2. **Deterministic Error Trapping:** If any step fails, the workflow aborts cleanly, records the failure, and triggers recovery rollback logic.
3. **Resilience to Agent Crashes:** Once the workflow is triggered on Google Cloud Workflows, it executes independently of the LLM agent session.

---

### Trade-Off 2: Deterministic Guardrails vs. Pure Autonomous Control

| Dimension | Pure Autonomous LLM Control | Hybrid Deterministic Control Plane (Our Choice) |
| :--- | :--- | :--- |
| **State Validation** | Trust LLM output | Mathematical invariant checks before every mutation |
| **Failure Handling** | LLM must notice error and try to self-heal | Control plane rejects invalid operations immediately with explicit error codes |
| **SLA Guarantees** | Probabilistic | Mathematically verified (Earliest Deadline First ranking) |
| **Safety Invariant** | Potential for GPU over-subscription or OOM crashes | Strict invariant: $\sum \text{allocated} \le \text{capacity}$ enforced in code |

#### The Strict Safety Boundary Invariant
The LLM is **never** granted permission to directly mutate data structures or execute raw shell commands. All operations pass through the **Deterministic Scheduler Control Plane**:

```python
# scheduler/control_plane/scheduler.py
def start_job(self, job_id: str, resource_id: str) -> ActionResult:
    # 1. State machine validation
    job = self.backend.get_job(job_id)
    if job.status not in (JobStatus.QUEUED, JobStatus.PAUSED):
        return ActionResult(success=False, error=f"Invalid transition from {job.status}")
    
    # 2. Capacity conservation validation
    resource = self.backend.get_resource(resource_id)
    if resource.available_gpu < job.gpu_required:
        return ActionResult(success=False, error="Insufficient GPU capacity")
    
    # 3. Apply state mutation only after ALL assertions pass
    return self.backend.start_job(job_id, resource_id)
```

---

### Trade-Off 3: In-Memory Simulation vs. Real RPC Telemetry

To enable fast test-driven development alongside real cloud deployment, we designed the **`ClusterBackend` Protocol**:

```python
# scheduler/control_plane/backend.py
@runtime_checkable
class ClusterBackend(Protocol):
    def get_cluster_state(self) -> ClusterState: ...
    def start_job(self, job_id: str, resource_id: str) -> Job: ...
    def pause_job(self, job_id: str) -> Job: ...
    def resume_job(self, job_id: str, resource_id: Optional[str] = None) -> Job: ...
```

- **`ClusterSimulator` Implementation:** Runs in-memory with zero network overhead, deterministic microsecond clock stepping, and synthetic training loss generation. Powers the 99-test automated suite.
- **`ComputeEngineAdapter` Implementation:** Communicates over HTTP with `/opt/ml-scheduler/daemon.py` on real Compute Engine instances, translating high-level actions into OS-level process management.
- **Result:** Switching between local simulation and real VM targets requires **zero lines of code change** in the scheduler, agent tools, or workflows.

---

## 2. HPC & ML Resource Scheduling Domain Concepts

### Preemption Strategies in Machine Learning

When a high-priority workload arrives on a fully occupied cluster, the scheduler must select an appropriate preemption strategy:

```
                            PREEMPTION STRATEGY SPECTRUM
                                         │
       ┌─────────────────────────────────┼─────────────────────────────────┐
       ▼                                 ▼                                 ▼
┌───────────────┐               ┌─────────────────┐               ┌─────────────────┐
│ SIGSTOP /     │               │ Checkpoint &    │               │ Hard Process    │
│ SIGCONT       │               │ Evict (Resume)  │               │ Termination     │
│ (Memory Hold) │               │ (Full Free)     │               │ (SIGKILL)       │
└───────────────┘               └─────────────────┘               └─────────────────┘
```

1. **In-Memory Suspension (`SIGSTOP` / `SIGCONT`):**
   - *How it works:* Freezes the process execution thread. Retains GPU VRAM allocations.
   - *Use Case:* Temporary pause for short-duration priority bursts where memory is not contested.
2. **Checkpoint & Evict (Our Primary Strategy):**
   - *How it works:* Workload saves model weights/optimizer states to Cloud Storage / disk, releases GPU VRAM allocations, and transitions to `JobStatus.PAUSED`.
   - *Use Case:* Critical preemption where an incoming job requires the full GPU accelerator.
3. **Hard Termination (`SIGKILL`):**
   - *How it works:* Terminates process immediately without saving progress.
   - *Use Case:* Unresponsive nodes, hardware thermal runaway, or unrecoverable CUDA Out-of-Memory (OOM) faults.

### Handling GPU Resource Contention & OOM Mitigation

GPU memory (VRAM) is non-swappable in typical CUDA runtimes. Over-allocating VRAM by even 1 byte triggers an immediate `CUDA out of memory` runtime crash that terminates the workload.

The scheduler prevents OOM through strict mathematical sizing:
$$\text{Allocatable VRAM} = \text{Total Node VRAM} - \text{CUDA Runtime Reserve (approx 2GB)}$$
$$\sum_{j \in \text{RunningJobs}} j.\text{gpu\_required} \le \text{Node.\text{gpu\_capacity}}$$

### Deterministic Scheduling Policies

The system implements three formal scheduling rules in `scheduler/control_plane/policies.py`:

1. **Earliest Deadline First (EDF) with Priority Tiering:**
   $$\text{Rank}(J) = \text{PriorityWeight}(J.\text{priority}) \times 10^6 - (J.\text{deadline} - \text{CurrentTime})$$
2. **Workload Protection Invariant:**
   A job cannot be preempted if:
   - It is marked `CRITICAL` and is actively executing.
   - It has completed $\ge 90\%$ of its estimated runtime and is within 15 minutes of completion (to avoid wasting spent compute).
3. **Capacity Conservation Invariant:**
   At all times $t$:
   $$\forall \text{Resource } R: \quad \sum_{j \in R.\text{running\_jobs}} j.\text{cpu\_required} \le R.\text{cpu\_total}$$
   $$\forall \text{Resource } R: \quad \sum_{j \in R.\text{running\_jobs}} j.\text{gpu\_required} \le R.\text{gpu\_total}$$

---

## 3. System Resiliency & Infrastructure Design

### Event Deduplication & Idempotency Pipeline

In distributed systems, Pub/Sub transports guarantee *at-least-once* delivery. Network re-transmissions could trigger duplicate agent scheduling cycles.

```
Incoming Event ──> [ SHA256 Hash ] ──> [ Deduplication Window Cache ]
                                                  │
                            ┌─────────────────────┴─────────────────────┐
                            ▼                                           ▼
                     [ Already Seen ]                            [ New Event ]
                            │                                           │
                     (Acknowledge & Drop)                        (Process & Route)
```

1. **Deterministic Deduplication Key:** 
   $$\text{Key} = \text{SHA256}(\text{event\_type} + \text{job\_id} + \text{payload\_hash} + \text{minute\_bucket})$$
2. **Sliding-Window Cache:** Maintains seen keys in an in-memory TTL set.
3. **Correlation ID Propagation:** Every event carries a `correlation_id` (e.g. `corr-crit-job-a1b2c3d4`) that is forwarded through the event processor, ADK agent prompt, Cloud Workflow parameters, Firestore audit document, and SSE dashboard events.

### Security & Least-Privilege Daemon Design

The Compute Engine node daemon (`/opt/ml-scheduler/daemon.py`) enforces strict security rules:
- **No Raw Shell Execution:** Never exposes endpoints that accept arbitrary shell strings or python `eval()` statements.
- **Typed Pydantic Schemas:** All operations require strict schemas (`JobActionPayload`, `NodeAllocationPayload`).
- **Path Sanitization:** File operations are strictly confined to `/opt/ml-scheduler/`.

---

## 4. Architectural Alternatives Matrix

### Agent Frameworks Comparison

| Feature | Google ADK + Gemini 2.0 (Selected) | LangGraph | AutoGen |
| :--- | :--- | :--- | :--- |
| **GCP Native Integration** | First-class native support with Vertex AI & Cloud Run | Third-party wrapper | Third-party wrapper |
| **Typed Tool Calling** | Direct Python function schema reflection | Custom graph state schemas | Conversational agents |
| **Deterministic Guardrails** | Easy separation of cognitive tools from deterministic engine | Supported via state machine edges | Difficult; tends toward conversational drift |
| **Cold Start Performance** | Fast startup with minimal runtime overhead | Medium overhead | High multi-agent conversation overhead |

### Orchestration Engines Comparison

| Feature | Google Cloud Workflows (Selected) | Temporal.io | Celery / Redis |
| :--- | :--- | :--- | :--- |
| **Infrastructure Overhead** | Zero (Serverless managed by GCP) | Requires maintaining Temporal cluster & Cassandra/PostgreSQL | Requires maintaining Redis & worker fleet |
| **Declarative YAML Definitions** | Native YAML support with step-level error handling | Code-based workflows (Python/Go) | Imperative task chaining |
| **Security & IAM** | Integrated GCP IAM service accounts | Custom RBAC | Application-level |
| **Execution Guarantees** | Step-level retry, state checkpoints, idempotency | Full event sourcing | Basic task retry |

### Node Control Plane Comparison

| Feature | Custom FastAPI Daemon (Selected) | Kubernetes Kubelet | Slurm Workload Manager |
| :--- | :--- | :--- | :--- |
| **Footprint** | Lightweight (<50MB RAM, fast boot) | Heavy (container runtime, overlay network) | Heavy (C daemon, Slurmdbd database) |
| **ML Telemetry Integration** | Native GPU telemetry (loss, VRAM, temp) | Requires Prometheus + DCGM Exporter | Requires Slurm accounting plugins |
| **Preemption Flexibility** | Instant fine-grained process pause/resume | Pod eviction & recreation | Shell script epilogues |
| **Hackathon Portability** | Zero-dependency local and cloud operation | Requires Minikube/GKE | Requires multi-node Linux cluster |
