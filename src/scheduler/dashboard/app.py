from __future__ import annotations

"""FastAPI Web Application and REST/SSE API for the Observability Dashboard."""

import asyncio
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .state_manager import DashboardStateManager
from ..config import check_subsystem_health

logger = logging.getLogger(__name__)


# -----------------------------------------------------------------------------
# Request / Response Schemas
# -----------------------------------------------------------------------------

class CriticalJobTriggerRequest(BaseModel):
    name: str = Field(default="urgent-llama3-lora-finetune", description="Name of the critical job.")
    gpu_required: float = Field(default=1.0, ge=0.0, description="GPUs required.")
    cpu_required: float = Field(default=8.0, ge=0.0, description="CPUs required.")
    memory_required_gb: float = Field(default=64.0, ge=0.0, description="Memory required in GB.")
    estimated_runtime_minutes: float = Field(default=45.0, gt=0.0, description="Estimated duration.")
    deadline_minutes: float = Field(default=60.0, gt=0.0, description="Minutes from now until deadline.")
    correlation_id: Optional[str] = Field(default=None, description="Optional tracking correlation ID.")


class ResourceSpikeTriggerRequest(BaseModel):
    resource_id: str = Field(default="node-gpu-a100-1", description="Target compute node.")
    cpu_spike_pct: float = Field(default=98.0, ge=0.0, le=100.0, description="Simulated CPU % spike.")
    memory_spike_pct: float = Field(default=95.0, ge=0.0, le=100.0, description="Simulated RAM % spike.")
    correlation_id: Optional[str] = Field(default=None, description="Optional tracking correlation ID.")


class JobFailureTriggerRequest(BaseModel):
    job_id: Optional[str] = Field(default=None, description="Target job ID to fail.")
    failure_reason: str = Field(default="CUDA Out of Memory in forward pass (OOM)", description="Reason for crash.")
    correlation_id: Optional[str] = Field(default=None, description="Optional tracking correlation ID.")


class JobCompleteTriggerRequest(BaseModel):
    job_id: str = Field(..., description="Target job ID to mark completed.")
    correlation_id: Optional[str] = Field(default=None, description="Optional tracking correlation ID.")


class RegisterComputeNodeRequest(BaseModel):
    node_id: str = Field(..., description="Unique compute node identifier.")
    gpu_type: Optional[str] = Field(default="CPU_STANDARD", description="GPU or CPU accelerator type.")
    vram_gb: float = Field(default=0.0, ge=0.0, description="VRAM capacity in GB.")
    cpu_cores: float = Field(default=4.0, gt=0.0, description="Allocatable CPU cores.")
    memory_gb: float = Field(default=16.0, gt=0.0, description="Total system memory in GB.")
    status: str = Field(default="IDLE", description="Node status: IDLE, BUSY, PAUSED, OFFLINE, MAINTENANCE.")
    provider_type: str = Field(default="SIMULATED", description="Provider backend: SIMULATED or GCP.")
    execution_mode: Optional[str] = Field(default=None, description="Execution mode: SIMULATED or REAL_GCP.")


class ToggleComputeModeRequest(BaseModel):
    execution_mode: Optional[str] = Field(default=None, description="Execution mode: SIMULATED or REAL_GCP / GCP.")
    mode: Optional[str] = Field(default=None, description="Alias for execution_mode.")
    node_id: Optional[str] = Field(default=None, description="Optional target node ID for per-node toggle.")



# -----------------------------------------------------------------------------
# Application Factory
# -----------------------------------------------------------------------------

def create_dashboard_app(
    state_manager: Optional[DashboardStateManager] = None,
    title: str = "Autonomous ML Workload Scheduler Dashboard",
) -> FastAPI:
    """Create and configure the FastAPI Observability Dashboard application."""
    manager = state_manager or DashboardStateManager()

    app = FastAPI(
        title=title,
        version="0.8.0",
        description="Multimodal Observability & Live Agent Reasoning Control Panel for Autonomous ML Scheduling.",
    )

    # Enable CORS for local development and embedded frames
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Store state manager in application state
    app.state.manager = manager

    # -------------------------------------------------------------------------
    # Health & System Status
    # -------------------------------------------------------------------------

    @app.get("/health", tags=["System"])
    def health_check() -> Dict[str, Any]:
        """Health check endpoint with deep subsystem connectivity diagnostics."""
        diag = check_subsystem_health(
            backend=manager.scheduler.backend if hasattr(manager, "scheduler") else None,
            storage=manager.storage_repo if hasattr(manager, "storage_repo") else None,
            pubsub=manager.pubsub if hasattr(manager, "pubsub") else None,
        )
        return {
            "status": diag["status"],
            "service": "ml-workload-scheduler-observability",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "version": "0.8.0",
            "components": diag["components"],
            "details": diag["details"],
        }

    # -------------------------------------------------------------------------
    # Stream 1: Cluster & Hardware Telemetry
    # -------------------------------------------------------------------------

    @app.get("/api/v1/cluster/state", tags=["Observability"])
    @app.get("/api/cluster/state", tags=["Observability"])
    def get_cluster_state() -> Dict[str, Any]:
        """Retrieve point-in-time cluster state, node allocations, and utilization percentages."""
        return manager.get_cluster_state()

    @app.get("/api/v1/resources", tags=["Observability"])
    def get_resources() -> List[Dict[str, Any]]:
        """Retrieve list of all compute resources and hardware accelerators."""
        return manager.get_resources()

    @app.get("/api/v1/telemetry", tags=["Observability"])
    def get_telemetry() -> Dict[str, Any]:
        """Retrieve real-time telemetry curves (loss trends, epoch progression, hardware power/temp)."""
        return manager.get_telemetry()

    @app.get("/api/v1/nodes/{node_id}/logs", tags=["Observability"])
    @app.get("/api/nodes/{node_id}/logs", tags=["Observability"])
    def get_node_logs(
        node_id: str,
        limit: Optional[int] = Query(None, description="Max lines of terminal logs to retrieve"),
        format: Optional[str] = Query("json", description="Output format: json or text"),
    ) -> Any:
        """Retrieve simulated device terminal stdout/stderr logs for a specific compute node."""
        logs = manager.get_node_terminal_logs(node_id, limit=limit)
        raw_logs = manager.get_node_raw_terminal_logs(node_id, limit=limit)
        if format == "text":
            return PlainTextResponse(raw_logs)
        return {
            "node_id": node_id,
            "logs": logs,
            "raw": raw_logs,
            "total_lines": len(logs),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    @app.get("/api/v1/nodes/{node_id}/raw_logs", tags=["Observability"])
    @app.get("/api/nodes/{node_id}/raw_logs", tags=["Observability"])
    def get_node_raw_logs(
        node_id: str,
        limit: Optional[int] = Query(None, description="Max lines of terminal logs to retrieve"),
    ) -> PlainTextResponse:
        """Retrieve raw newline-delimited terminal logs for direct stream/terminal display."""
        raw_logs = manager.get_node_raw_terminal_logs(node_id, limit=limit)
        return PlainTextResponse(raw_logs)


    # -------------------------------------------------------------------------
    # Dynamic Compute Management Endpoints (Requirement 4)
    # -------------------------------------------------------------------------

    @app.post("/api/compute/nodes", tags=["Dynamic Compute"])
    @app.post("/api/v1/compute/nodes", tags=["Dynamic Compute"])
    def register_compute_node(req: RegisterComputeNodeRequest) -> Dict[str, Any]:
        """Add and register a new dynamic compute node spec at runtime without hardcoding."""
        try:
            return manager.register_compute_node(req.model_dump() if hasattr(req, "model_dump") else req.dict())
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Failed to register compute node: {str(e)}")

    @app.get("/api/compute/nodes", tags=["Dynamic Compute"])
    @app.get("/api/v1/compute/nodes", tags=["Dynamic Compute"])
    def list_compute_nodes() -> List[Dict[str, Any]]:
        """List all registered compute nodes, hardware specifications, and real-time metrics."""
        return manager.list_compute_nodes()

    @app.put("/api/compute/mode", tags=["Dynamic Compute"])
    @app.put("/api/v1/compute/mode", tags=["Dynamic Compute"])
    def toggle_compute_mode(req: ToggleComputeModeRequest) -> Dict[str, Any]:
        """Toggle execution mode globally or per-node between SIMULATED and REAL_GCP."""
        target_mode = req.execution_mode or req.mode
        if not target_mode:
            raise HTTPException(status_code=400, detail="Missing required 'execution_mode' or 'mode' in request body.")
        try:
            return manager.set_execution_mode(mode=target_mode, node_id=req.node_id)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Failed to toggle compute mode: {str(e)}")


    # -------------------------------------------------------------------------
    # Stream 2: Workload Queue & State Machine
    # -------------------------------------------------------------------------

    @app.get("/api/v1/jobs", tags=["Observability"])
    def get_jobs() -> List[Dict[str, Any]]:
        """Retrieve all workloads enriched with priority, state machine status, and deadline countdowns."""
        return manager.get_jobs()

    # -------------------------------------------------------------------------
    # Stream 3: Live Agent Reasoning Feed (Multimodal Chronicle)
    # -------------------------------------------------------------------------

    @app.get("/api/v1/events/activity", tags=["Agent Reasoning"])
    def get_activity_feed(
        correlation_id: Optional[str] = Query(None, description="Filter by correlation ID"),
        limit: int = Query(50, ge=1, le=200, description="Number of recent activities to return"),
    ) -> List[Dict[str, Any]]:
        """Retrieve the 7-step autonomous reasoning activity chronicle."""
        return manager.get_activity_feed(correlation_id=correlation_id, limit=limit)

    # -------------------------------------------------------------------------
    # Stream 4: Decision Audit & Correlation Inspector
    # -------------------------------------------------------------------------

    @app.get("/api/v1/decisions", tags=["Audit Memory"])
    def get_decisions(
        correlation_id: Optional[str] = Query(None, description="Filter by correlation ID"),
        limit: int = Query(50, ge=1, le=200, description="Max decision records to return"),
    ) -> List[Dict[str, Any]]:
        """Retrieve immutable decision records from Firestore / Memory audit storage."""
        return manager.get_decisions(correlation_id=correlation_id, limit=limit)

    # -------------------------------------------------------------------------
    # Demo Scenario Control Bar (Interactive Triggers)
    # -------------------------------------------------------------------------

    @app.post("/api/v1/scenarios/trigger_critical_job", tags=["Demo Scenarios"])
    def trigger_critical_job(request: Optional[CriticalJobTriggerRequest] = None) -> Dict[str, Any]:
        """Dispatches a JOB_SUBMITTED event for an urgent deadline-constrained LLM workload."""
        req = request or CriticalJobTriggerRequest()
        return manager.trigger_critical_job_submission(
            job_name=req.name,
            gpu_required=req.gpu_required,
            cpu_required=req.cpu_required,
            memory_required_gb=req.memory_required_gb,
            estimated_runtime_minutes=req.estimated_runtime_minutes,
            deadline_minutes=req.deadline_minutes,
            correlation_id=req.correlation_id,
        )

    @app.post("/api/v1/scenarios/trigger_resource_spike", tags=["Demo Scenarios"])
    def trigger_resource_spike(request: Optional[ResourceSpikeTriggerRequest] = None) -> Dict[str, Any]:
        """Dispatches a RESOURCE_SPIKE telemetry event inducing contention."""
        req = request or ResourceSpikeTriggerRequest()
        return manager.trigger_resource_spike(
            resource_id=req.resource_id,
            cpu_spike_pct=req.cpu_spike_pct,
            memory_spike_pct=req.memory_spike_pct,
            correlation_id=req.correlation_id,
        )

    @app.post("/api/v1/scenarios/trigger_job_failure", tags=["Demo Scenarios"])
    def trigger_job_failure(request: Optional[JobFailureTriggerRequest] = None) -> Dict[str, Any]:
        """Dispatches a JOB_FAILED event and activates autonomous failure recovery workflow."""
        req = request or JobFailureTriggerRequest()
        return manager.trigger_job_failure(
            job_id=req.job_id,
            failure_reason=req.failure_reason,
            correlation_id=req.correlation_id,
        )

    @app.post("/api/v1/scenarios/trigger_job_complete", tags=["Demo Scenarios"])
    @app.post("/api/v1/complete_job", tags=["Demo Scenarios"])
    def trigger_job_complete(request: JobCompleteTriggerRequest) -> Dict[str, Any]:
        """Dispatches a completion event for an active job, freeing resources and auto-scheduling next workloads."""
        res = manager.complete_job(
            job_id=request.job_id,
            correlation_id=request.correlation_id,
        )
        if not res:
            raise HTTPException(status_code=404, detail=f"Job '{request.job_id}' not found or already completed.")
        return res

    @app.post("/api/v1/scenarios/reset", tags=["Demo Scenarios"])
    @app.post("/api/v1/reset", tags=["Demo Scenarios"])
    @app.post("/api/reset", tags=["Demo Scenarios"])
    def reset_cluster_state() -> Dict[str, Any]:
        """Resets the simulator/VM, storage repositories, and chronicle back to initial clean demo state and triggers event evaluation."""
        return manager.reset_cluster_state()

    # -------------------------------------------------------------------------
    # Real-Time SSE Stream Endpoint
    # -------------------------------------------------------------------------

    # -------------------------------------------------------------------------
    # Real-Time SSE Stream Endpoint
    # -------------------------------------------------------------------------

    @app.get("/api/v1/stream/events", tags=["Live Stream"])
    @app.get("/api/v1/events/stream", tags=["Live Stream"])
    @app.get("/events/stream", tags=["Live Stream"])
    async def stream_live_events(request: Request) -> StreamingResponse:
        """Server-Sent Events (SSE) stream delivering real-time cluster telemetry and activity items."""
        queue: asyncio.Queue[str] = asyncio.Queue()

        def on_activity(item: Dict[str, Any]):
            try:
                msg = f"event: activity\ndata: {json.dumps(item)}\n\n"
                queue.put_nowait(msg)
            except Exception:
                pass

        manager.subscribe_activity(on_activity)

        async def event_generator():
            try:
                # Send immediate connection ack and initial snapshot
                yield "event: connected\ndata: {\"status\": \"ok\"}\n\n"

                initial_state = manager.get_cluster_state()
                yield f"event: snapshot\ndata: {json.dumps(initial_state)}\n\n"

                while True:
                    if await request.is_disconnected():
                        break

                    try:
                        msg = await asyncio.wait_for(queue.get(), timeout=2.0)
                        yield msg
                    except asyncio.TimeoutError:
                        heartbeat_data = {
                            "timestamp": datetime.now(timezone.utc).isoformat(),
                            "utilization": manager.get_cluster_state()["overall_utilization"],
                            "counts": manager.get_cluster_state()["counts"],
                        }
                        yield f"event: heartbeat\ndata: {json.dumps(heartbeat_data)}\n\n"
            finally:
                manager.unsubscribe_activity(on_activity)

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache, no-transform",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
                "Content-Type": "text/event-stream",
            },
        )

    @app.get("/api/v1/telemetry/stream-reasoning", tags=["Live Stream"])
    @app.get("/api/telemetry/stream-reasoning", tags=["Live Stream"])
    @app.get("/telemetry/stream-reasoning", tags=["Live Stream"])
    @app.get("/api/v1/stream/reasoning", tags=["Live Stream"])
    async def stream_reasoning_events(request: Request) -> StreamingResponse:
        """Server-Sent Events (SSE) stream delivering real-time agent reasoning steps,
        fine-grained hardware constraint checks, and negative preemption thought traces.
        """
        queue: asyncio.Queue[Dict[str, Any]] = asyncio.Queue()

        def on_reasoning(event_payload: Dict[str, Any]):
            try:
                queue.put_nowait(event_payload)
            except Exception:
                pass

        manager.subscribe_reasoning(on_reasoning)

        async def reasoning_generator():
            try:
                # Send immediate connection ack
                yield f"event: connected\ndata: {json.dumps({'status': 'ok', 'timestamp': datetime.now(timezone.utc).isoformat()})}\n\n"

                # If there are recent decisions, send the most recent decision as initial thought context
                recent_decisions = manager.get_decisions(limit=1)
                if recent_decisions:
                    yield f"event: decision_snapshot\ndata: {json.dumps(recent_decisions[0])}\n\n"

                while True:
                    if await request.is_disconnected():
                        break

                    try:
                        event_payload = await asyncio.wait_for(queue.get(), timeout=2.0)
                        ev_type = event_payload.get("event_type", "reasoning")
                        yield f"event: {ev_type}\ndata: {json.dumps(event_payload)}\n\n"
                    except asyncio.TimeoutError:
                        heartbeat = {
                            "event_type": "heartbeat",
                            "timestamp": datetime.now(timezone.utc).isoformat(),
                            "status": "active",
                        }
                        yield f"event: heartbeat\ndata: {json.dumps(heartbeat)}\n\n"
            finally:
                manager.unsubscribe_reasoning(on_reasoning)

        return StreamingResponse(
            reasoning_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache, no-transform",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
                "Content-Type": "text/event-stream",
            },
        )


    # -------------------------------------------------------------------------
    # Single-Page Frontend HTML UI & Static File Mounts
    # -------------------------------------------------------------------------

    def _resolve_index_html_path() -> Optional[Path]:
        """Dynamically resolve the absolute path to index.html across local and container environments."""
        candidate_paths = [
            Path(__file__).resolve().parent / "static" / "index.html",
            Path("/app/static/index.html"),
            Path.cwd() / "static" / "index.html",
            Path("/app/src/scheduler/dashboard/static/index.html"),
            Path.cwd() / "src" / "scheduler" / "dashboard" / "static" / "index.html",
            Path(__file__).parent / "static" / "index.html",
        ]
        for p in candidate_paths:
            try:
                if p.is_file():
                    return p
            except Exception:
                continue
        return None

    def _resolve_static_directory() -> Optional[Path]:
        """Dynamically resolve the directory containing static assets."""
        candidate_dirs = [
            Path(__file__).resolve().parent / "static",
            Path("/app/static"),
            Path.cwd() / "static",
            Path("/app/src/scheduler/dashboard/static"),
            Path.cwd() / "src" / "scheduler" / "dashboard" / "static",
            Path(__file__).parent / "static",
        ]
        for d in candidate_dirs:
            try:
                if d.is_dir():
                    return d
            except Exception:
                continue
        return None

    @app.get("/", response_class=HTMLResponse, tags=["Dashboard UI"])
    def get_dashboard_ui() -> HTMLResponse:
        """Serve the single-page Multimodal Observability Dashboard UI."""
        resolved_index = _resolve_index_html_path()
        if resolved_index and resolved_index.is_file():
            try:
                return HTMLResponse(content=resolved_index.read_text(encoding="utf-8"))
            except Exception as err:
                logger.error(f"Failed to read index.html from {resolved_index}: {err}")
        logger.warning("index.html could not be located on filesystem; returning fallback HTML.")
        return HTMLResponse(content="<h1>Autonomous ML Scheduler Dashboard</h1><p>UI loading...</p>")

    resolved_static_dir = _resolve_static_directory()
    if resolved_static_dir and resolved_static_dir.is_dir():
        app.mount("/static", StaticFiles(directory=str(resolved_static_dir), html=True), name="static")

    return app

