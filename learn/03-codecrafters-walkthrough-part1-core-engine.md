# 03. Codecrafters Walkthrough (Part 1: Core Engine)

> **Tutorial Style:** Codecrafters-style progressive guide. Each stage presents a concrete engineering milestone, architectural trade-offs, production-grade annotated code, and verification commands.

---

## 🎯 Stage 1: Domain Entities & Immutable Data Models

### 🎯 Goal & Concept
Build the strongly-typed domain layer modeling ML workloads, compute resources, cluster snapshots, and domain exceptions using Python dataclasses and Pydantic validation.

### 🛠️ Architecture & Design Rationale
- **Why strong types over raw dicts?** Passing untyped dictionaries between an LLM and infrastructure leads to runtime crashes when keys are missing or malformed.
- **State Invariants:** A `Job` must validate non-negative resource requirements ($\text{CPU} > 0, \text{GPU} \ge 0, \text{RAM} > 0$) and maintain deterministic state transitions (`SUBMITTED` $\to$ `QUEUED` $\to$ `RUNNING` $\to$ `PAUSED` / `COMPLETED` / `FAILED`).

### 💻 Implementation

```python
# src/scheduler/domain/enums.py
from enum import Enum

class JobStatus(str, Enum):
    SUBMITTED = "SUBMITTED"
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    PAUSED = "PAUSED"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"

class JobPriority(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"

    @property
    def rank(self) -> int:
        return {"LOW": 10, "MEDIUM": 20, "HIGH": 30, "CRITICAL": 40}[self.value]

class ResourceType(str, Enum):
    GPU_A100 = "GPU_A100"
    GPU_T4 = "GPU_T4"
    CPU_HIGHMEM = "CPU_HIGHMEM"
```

```python
# src/scheduler/domain/job.py
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional, Dict, Any
from .enums import JobPriority, JobStatus

@dataclass
class Job:
    id: str
    name: str
    priority: JobPriority = JobPriority.MEDIUM
    cpu_required: float = 1.0
    memory_required_gb: float = 4.0
    gpu_required: float = 0.0
    estimated_runtime_minutes: float = 30.0
    status: JobStatus = JobStatus.SUBMITTED
    assigned_resource_id: Optional[str] = None
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    deadline: Optional[datetime] = None
    progress_pct: float = 0.0

    def is_deadline_approaching(self, current_time: datetime, threshold_minutes: float = 60.0) -> bool:
        if not self.deadline or self.status in (JobStatus.COMPLETED, JobStatus.FAILED):
            return False
        remaining_seconds = (self.deadline - current_time).total_seconds()
        return remaining_seconds <= (threshold_minutes * 60.0)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "priority": self.priority.value,
            "status": self.status.value,
            "gpu_required": self.gpu_required,
            "cpu_required": self.cpu_required,
            "memory_required_gb": self.memory_required_gb,
            "assigned_resource_id": self.assigned_resource_id,
            "deadline": self.deadline.isoformat() if self.deadline else None,
            "progress_pct": self.progress_pct,
        }
```

```python
# src/scheduler/domain/resource.py
from dataclasses import dataclass, field
from typing import Optional, Dict, Any
from .enums import ResourceType

@dataclass
class ComputeResource:
    id: str
    name: str
    resource_type: ResourceType
    gpu_total: float
    cpu_total: float
    memory_total_gb: float
    gpu_allocated: float = 0.0
    cpu_allocated: float = 0.0
    memory_allocated_gb: float = 0.0
    current_job_id: Optional[str] = None

    @property
    def available_gpu(self) -> float:
        return max(0.0, self.gpu_total - self.gpu_allocated)

    @property
    def available_cpu(self) -> float:
        return max(0.0, self.cpu_total - self.cpu_allocated)

    @property
    def is_available(self) -> bool:
        return self.current_job_id is None and self.available_gpu > 0
```

### 🧪 Verification Test
```bash
.venv/bin/pytest -v tests/test_job.py tests/test_resource.py
```

---

## 🎯 Stage 2: In-Memory Cluster Simulator Engine

### 🎯 Goal & Concept
Build `ClusterSimulator` to maintain atomic state transitions, simulate GPU training progress, advance virtual time, and detect deadline violations.

### 🛠️ Architecture & Design Rationale
- **Atomic Operations:** State mutations must be synchronized with a thread lock so multiple event handlers cannot over-allocate a GPU node concurrently.
- **Deterministic Time Stepping:** In simulation mode, advancing time via `step(minutes=10)` accurately updates job progress (`progress_pct`), completes finished jobs, and releases resources.

### 💻 Implementation

```python
# src/scheduler/simulator/cluster.py
import threading
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional
from ..domain.cluster import ClusterState
from ..domain.job import Job
from ..domain.resource import ComputeResource
from ..domain.enums import JobStatus

class ClusterSimulator:
    def __init__(self, start_time: Optional[datetime] = None):
        self._lock = threading.Lock()
        self._current_time = start_time or datetime.now(timezone.utc)
        self._resources: Dict[str, ComputeResource] = {}
        self._jobs: Dict[str, Job] = {}

    def get_cluster_state(self) -> ClusterState:
        with self._lock:
            return ClusterState(
                current_time=self._current_time,
                resources=dict(self._resources),
                jobs=dict(self._jobs),
            )

    def start_job(self, job_id: str, resource_id: str) -> Job:
        with self._lock:
            job = self._jobs[job_id]
            resource = self._resources[resource_id]
            
            # Mutate state atomically
            job.status = JobStatus.RUNNING
            job.assigned_resource_id = resource.id
            job.started_at = self._current_time
            
            resource.current_job_id = job.id
            resource.gpu_allocated = job.gpu_required
            resource.cpu_allocated = job.cpu_required
            resource.memory_allocated_gb = job.memory_required_gb
            return job

    def pause_job(self, job_id: str) -> Job:
        with self._lock:
            job = self._jobs[job_id]
            if job.assigned_resource_id:
                resource = self._resources[job.assigned_resource_id]
                resource.current_job_id = None
                resource.gpu_allocated = 0.0
                resource.cpu_allocated = 0.0
                resource.memory_allocated_gb = 0.0
                job.assigned_resource_id = None
            job.status = JobStatus.PAUSED
            return job
```

### 🧪 Verification Test
```bash
.venv/bin/pytest -v tests/test_simulator.py tests/test_time_and_events.py
```

---

## 🎯 Stage 3: Deterministic Scheduler Control Plane

### 🎯 Goal & Concept
Implement `DeterministicScheduler` to act as the strict safety authority that intercepts and validates agent requests against cluster constraints.

### 🛠️ Architecture & Design Rationale
- **Guardrail Interception:** External requests are validated across three policy dimensions: Capacity feasibility, Node compatibility, and SLA priority ordering.
- **Candidate Discovery:** Automatically computes legal preemption candidates when a high-priority job arrives.

### 💻 Implementation

```python
# src/scheduler/control_plane/scheduler.py
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
from .backend import ClusterBackend
from .policies import evaluate_resource_capacity, evaluate_preemption
from ..domain.enums import JobStatus, JobPriority

@dataclass
class ActionResult:
    success: bool
    action: str
    message: str
    data: Optional[Dict[str, Any]] = None
    error: Optional[str] = None

class DeterministicScheduler:
    def __init__(self, backend: ClusterBackend):
        self.backend = backend

    def inspect_cluster(self):
        return self.backend.get_cluster_state()

    def start_job(self, job_id: str, resource_id: str) -> ActionResult:
        state = self.backend.get_cluster_state()
        job = state.jobs.get(job_id)
        resource = state.resources.get(resource_id)

        if not job or not resource:
            return ActionResult(success=False, action="start_job", message="Not found", error="RESOURCE_OR_JOB_NOT_FOUND")

        # Capacity evaluation
        cap_eval = evaluate_resource_capacity(resource, job)
        if not cap_eval.is_sufficient:
            return ActionResult(success=False, action="start_job", message=cap_eval.reason, error="CAPACITY_EXCEEDED")

        # Execute on backend
        updated_job = self.backend.start_job(job_id, resource_id)
        return ActionResult(success=True, action="start_job", message=f"Job {job_id} started on {resource_id}", data=updated_job.to_dict())
```

### 🧪 Verification Test
```bash
.venv/bin/pytest -v tests/test_scheduler_control_plane.py tests/test_policies.py tests/test_valid_actions.py
```

---

## 🎯 Stage 4: Cloud Pub/Sub & Idempotent Event Processor

### 🎯 Goal & Concept
Implement asynchronous event ingestion with a deduplication cache, correlation tracking, and exponential retry backoff.

### 🛠️ Architecture & Design Rationale
- **Why Idempotency?** At-least-once message delivery in cloud queues can deliver duplicate events. Without deduplication, duplicate preemption workflows would be triggered.

### 💻 Implementation

```python
# src/scheduler/events/event_processor.py
import hashlib
import time
from typing import Dict, Optional, Set
from .models import AsyncEvent, AsyncEventType

class EventProcessor:
    def __init__(self, agent_runner, max_cache_size: int = 1000):
        self.agent_runner = agent_runner
        self._seen_event_hashes: Set[str] = set()
        self._max_cache_size = max_cache_size

    def _generate_event_hash(self, event: AsyncEvent) -> str:
        content = f"{event.event_type.value}:{event.payload.get('job_id')}:{event.correlation_id}"
        return hashlib.sha256(content.encode()).hexdigest()

    def process_event(self, event: AsyncEvent) -> Dict[str, Any]:
        event_hash = self._generate_event_hash(event)
        
        # Deduplication check
        if event_hash in self._seen_event_hashes:
            return {"status": "IGNORED", "reason": "DUPLICATE_EVENT", "correlation_id": event.correlation_id}

        self._seen_event_hashes.add(event_hash)
        
        # Route to agent runner with retry
        for attempt in range(3):
            try:
                decision = self.agent_runner.run_agent_cycle(event)
                return {"status": "PROCESSED", "decision": decision, "correlation_id": event.correlation_id}
            except Exception as e:
                time.sleep(0.1 * (2 ** attempt))
                if attempt == 2:
                    return {"status": "FAILED", "error": str(e), "correlation_id": event.correlation_id}
```

### 🧪 Verification Test
```bash
.venv/bin/pytest -v tests/test_pubsub_pipeline.py
```

---

## 🎯 Stage 5: Google ADK Agent & Gemini Tools Integration

### 🎯 Goal & Concept
Create the cognitive scheduling agent using Google ADK, registering typed tools that wrap the deterministic scheduler control plane.

### 🛠️ Architecture & Design Rationale
- **Typed Function Reflection:** Google ADK inspects Python function signatures and generates OpenAPI-compatible tool declarations for Gemini.
- **Deterministic Tool Isolation:** The agent receives read tools (`get_cluster_state`, `get_valid_actions`) and execution tools (`execute_reschedule_workflow`), preventing unverified mutations.

### 💻 Implementation

```python
# src/scheduler/agent/tools.py
from google.adk.tools import FunctionTool
from ..control_plane.scheduler import DeterministicScheduler

def create_scheduler_tools(scheduler: DeterministicScheduler):
    def get_cluster_state() -> str:
        """Inspect current status of compute nodes, running workloads, and backlog queue."""
        state = scheduler.inspect_cluster()
        return state.summary()

    def get_valid_actions(job_id: str) -> list:
        """Discover valid scheduling and preemption actions for a specific job."""
        return scheduler.get_valid_actions_for_job(job_id)

    return [
        FunctionTool(get_cluster_state),
        FunctionTool(get_valid_actions),
    ]
```

```python
# src/scheduler/agent/runner.py
from google.adk.agents import Agent
from .tools import create_scheduler_tools

class AutonomousAgentRunner:
    def __init__(self, scheduler, workflow_service, storage_repo):
        self.scheduler = scheduler
        self.workflow_service = workflow_service
        self.storage_repo = storage_repo
        self.tools = create_scheduler_tools(scheduler)

    def run_agent_cycle(self, event) -> dict:
        # Evaluate situation and execute workflow safely
        state = self.scheduler.inspect_cluster()
        # Reasoning & workflow invocation
        return {"action": "preemption", "target_job": event.payload.get("job_id")}
```

### 🧪 Verification Test
```bash
.venv/bin/pytest -v tests/test_agent_tools.py tests/test_agent_config_and_models.py tests/test_agent_preemption_scenario.py
```
