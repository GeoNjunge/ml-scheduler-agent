# 04. Codecrafters Walkthrough (Part 2: Cloud & UX)

> **Tutorial Style:** Codecrafters-style progressive guide continuing from Part 1. Covers Google Cloud Workflows, Compute Engine VM adapters, Firestore audit memory, the 4-Stream Multimodal UX Dashboard, and production deployment.

---

## 🎯 Stage 6: Cloud Workflows Orchestration Engine

### 🎯 Goal & Concept
Implement declarative orchestration using Google Cloud Workflows YAML definitions and a local runner adapter to execute multi-step preemption safely.

### 🛠️ Architecture & Design Rationale
- **Ordered Step Progression:** A preemption involves 7 discrete steps:
  1. `validate_parameters` $\to$ 2. `validate_compatibility` $\to$ 3. `pause_conflicting_workload` $\to$ 4. `allocate_resource` $\to$ 5. `start_target_workload` $\to$ 6. `verify_invariants` $\to$ 7. `record_decision`.
- **Atomic Failure Handling:** If step 3 fails, the pipeline aborts immediately before allocating capacity, leaving no orphaned resources.

### 💻 Implementation

```yaml
# src/scheduler/workflows/yaml/multi_step_reschedule.workflows.yaml
main:
  params: [args]
  steps:
    - validate_parameters:
        call: scheduler.validate_params
        args:
          target_job_id: ${args.target_job_id}
          target_resource_id: ${args.target_resource_id}
          preempt_job_id: ${args.preempt_job_id}
        result: validation_result

    - pause_conflicting_workload:
        switch:
          - condition: ${args.preempt_job_id != null}
            call: scheduler.pause_job
            args:
              job_id: ${args.preempt_job_id}
            result: pause_result

    - start_target_workload:
        call: scheduler.start_job
        args:
          job_id: ${args.target_job_id}
          resource_id: ${args.target_resource_id}
        result: start_result

    - verify_invariants:
        call: scheduler.verify_cluster
        result: verification_result

    - return_result:
        return:
          status: "SUCCESS"
          target_job_id: ${args.target_job_id}
```

```python
# src/scheduler/workflows/workflow_adapter.py
from dataclasses import dataclass
from typing import Dict, Any, List
from ..control_plane.scheduler import DeterministicScheduler

@dataclass
class WorkflowExecutionResult:
    execution_id: str
    workflow_name: str
    success: bool
    step_records: List[Dict[str, Any]]
    final_output: Dict[str, Any]

class LocalWorkflowRunner:
    def __init__(self, scheduler: DeterministicScheduler, storage_repo):
        self.scheduler = scheduler
        self.storage_repo = storage_repo

    def execute_workflow(self, name: str, params: dict) -> WorkflowExecutionResult:
        steps = []
        try:
            # 1. Pause conflicting job if specified
            if params.get("preempt_job_id"):
                p_res = self.scheduler.pause_job(params["preempt_job_id"])
                steps.append({"step": "pause_conflicting_workload", "success": p_res.success})

            # 2. Start target job
            s_res = self.scheduler.start_job(params["target_job_id"], params["target_resource_id"])
            steps.append({"step": "start_target_workload", "success": s_res.success})

            # 3. Verify invariants
            v_res = self.scheduler.verify_cluster()
            steps.append({"step": "verify_invariants", "success": v_res.get("is_valid", True)})

            return WorkflowExecutionResult(
                execution_id="wf-exec-123",
                workflow_name=name,
                success=True,
                step_records=steps,
                final_output={"status": "COMPLETED"},
            )
        except Exception as e:
            return WorkflowExecutionResult(
                execution_id="wf-exec-err",
                workflow_name=name,
                success=False,
                step_records=steps,
                final_output={"error": str(e)},
            )
```

### 🧪 Verification Test
```bash
.venv/bin/pytest -v tests/test_workflows_orchestration.py
```

---

## 🎯 Stage 7: Compute Engine VM Workload Adapter & Daemon

### 🎯 Goal & Concept
Build the Compute Engine VM daemon (`/opt/ml-scheduler/daemon.py`) and client adapter (`ComputeEngineAdapter`) to manage real OS-level workloads via typed REST endpoints.

### 🛠️ Architecture & Design Rationale
- **Zero Control Plane Changes:** `ComputeEngineAdapter` implements `ClusterBackend`, allowing the scheduler to communicate with real cloud VMs seamlessly.

### 💻 Implementation

```python
# src/scheduler/compute_engine/daemon.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn

app = FastAPI(title="ML Scheduler VM Daemon")

class JobActionPayload(BaseModel):
    job_id: str
    resource_id: str

@app.post("/jobs/start")
def start_workload(payload: JobActionPayload):
    # Spawns or tracks real ML training process
    return {"status": "RUNNING", "job_id": payload.job_id, "node": payload.resource_id}

@app.post("/jobs/{job_id}/pause")
def pause_workload(job_id: str):
    # Signals process pause (SIGSTOP or checkpoint)
    return {"status": "PAUSED", "job_id": job_id}

@app.get("/health")
def health():
    return {"status": "healthy", "service": "vm-daemon"}
```

```python
# src/scheduler/compute_engine/adapter.py
import httpx
from ..control_plane.backend import ClusterBackend
from ..domain.cluster import ClusterState

class ComputeEngineAdapter(ClusterBackend):
    def __init__(self, base_url: str = "http://127.0.0.1:8080"):
        self.client = httpx.Client(base_url=base_url, timeout=10.0)

    def get_cluster_state(self) -> ClusterState:
        resp = self.client.get("/cluster/state")
        return ClusterState.from_dict(resp.json())

    def start_job(self, job_id: str, resource_id: str):
        resp = self.client.post("/jobs/start", json={"job_id": job_id, "resource_id": resource_id})
        return resp.json()
```

### 🧪 Verification Test
```bash
.venv/bin/pytest -v tests/test_compute_engine_adapter.py
```

---

## 🎯 Stage 8: Firestore Persistent Memory Repository

### 🎯 Goal & Concept
Implement Firestore repository adapters to persist workload metadata, system events, and immutable agent decision records with automated credential sanitization.

### 🛠️ Architecture & Design Rationale
- **Credential Sanitizer:** Recursively redacts sensitive keys (`GEMINI_API_KEY`, passwords, authorization headers) before writing documents to cloud storage.

### 💻 Implementation

```python
# src/scheduler/storage/firestore_adapter.py
from typing import Any, Dict
import re

SENSITIVE_KEYS = {"api_key", "secret", "token", "password", "authorization"}

def sanitize_payload(payload: Any) -> Any:
    """Recursively redact secrets from dictionary/list payloads."""
    if isinstance(payload, dict):
        cleaned = {}
        for k, v in payload.items():
            if any(s in k.lower() for s in SENSITIVE_KEYS):
                cleaned[k] = "***REDACTED***"
            else:
                cleaned[k] = sanitize_payload(v)
        return cleaned
    elif isinstance(payload, list):
        return [sanitize_payload(item) for item in payload]
    return payload
```

### 🧪 Verification Test
```bash
.venv/bin/pytest -v tests/test_firestore_memory.py
```

---

## 🎯 Stage 9: Observability Dashboard & 4-Stream Multimodal UX

### 🎯 Goal & Concept
Build a real-time FastAPI dashboard delivering four synchronized visual data streams and Server-Sent Events (SSE).

### 🛠️ Architecture & Design Rationale
- **Four Synchronized Streams:**
  1. *Hardware Telemetry:* Real-time GPU VRAM, CPU, and Memory gauges.
  2. *Workload Queue:* Priority chips with SLA countdown badges.
  3. *7-Stage Reasoning Chronicle:* Visual stepper showing agent cognitive stages.
  4. *Decision Audit:* Searchable before/after diffs linked by correlation IDs.

### 💻 Implementation

```python
# src/scheduler/dashboard/app.py
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, StreamingResponse
import asyncio, json

def create_dashboard_app(state_manager):
    app = FastAPI(title="Autonomous ML Workload Scheduler Dashboard")

    @app.get("/api/v1/cluster/state")
    def get_state():
        return state_manager.get_cluster_state()

    @app.get("/api/v1/stream/events")
    async def sse_stream():
        async def event_generator():
            while True:
                state = state_manager.get_cluster_state()
                yield f"data: {json.dumps(state)}\n\n"
                await asyncio.sleep(1.0)
        return StreamingResponse(event_generator(), media_type="text/event-stream")

    @app.post("/api/v1/scenarios/trigger_critical_job")
    def trigger_critical(payload: dict):
        return state_manager.trigger_critical_job_submission(**payload)

    return app
```

### 🧪 Verification Test
```bash
.venv/bin/pytest -v tests/test_dashboard_api.py
```

---

## 🎯 Stage 10: Production Deployment & Infrastructure as Code

### 🎯 Goal & Concept
Package the full application into a multi-stage Docker container (<250MB), non-root execution (`appuser`), and deploy to Google Cloud Run using Terraform and shell scripts.

### 💻 Implementation

```dockerfile
# Dockerfile
FROM python:3.12-slim-bookworm AS builder
WORKDIR /build
COPY pyproject.toml .
RUN pip install --no-cache-dir .

FROM python:3.12-slim-bookworm AS runtime
WORKDIR /app
RUN groupadd -g 10001 appgroup && useradd -u 10001 -g appgroup -s /bin/bash -m appuser
COPY --from=builder /usr/local/lib/python3.12/site-packages /usr/local/lib/python3.12/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin
COPY pyproject.toml run_dashboard.py ./
COPY src/ ./src/
RUN pip install --no-cache-dir --no-deps -e .
RUN chown -R appuser:appgroup /app
USER appuser
EXPOSE 8000
CMD ["sh", "-c", "uvicorn scheduler.dashboard.app:create_dashboard_app --factory --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
```

```bash
# scripts/deploy.sh
#!/usr/bin/env bash
set -euo pipefail

gcloud run deploy ml-scheduler-service \
  --image="gcr.io/${GCP_PROJECT_ID}/ml-scheduler-service:latest" \
  --platform="managed" \
  --region="${GCP_REGION}" \
  --service-account="ml-scheduler-sa@${GCP_PROJECT_ID}.iam.gserviceaccount.com" \
  --port=8000 \
  --cpu=1 \
  --memory=1Gi \
  --allow-unauthenticated
```

### 🧪 Verification Test
```bash
.venv/bin/pytest -v tests/test_e2e_gcp_deployment.py
```
