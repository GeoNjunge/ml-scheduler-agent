"""VM Workload Scheduler Daemon for Google Cloud Compute Engine.

Runs locally or as a systemd service inside a Compute Engine VM.
Manages declarative YAML state (/opt/ml-scheduler/jobs.yaml, resources.yaml, state.yaml),
reconciles desired state with running worker processes, tracks simulated ML telemetry,
and serves a secure, typed REST control plane API via FastAPI.

SECURITY INVARIANT:
Arbitrary shell execution is strictly forbidden. The API only accepts typed JSON
payloads matching verified workload lifecycle operations.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Union
import uuid

from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field
import yaml

from ..domain.cluster import ClusterState
from ..domain.enums import JobPriority, JobStatus, ResourceStatus, ResourceType, WorkloadType
from ..domain.exceptions import (
    InvalidStateTransitionError,
    JobNotFoundError,
    ResourceCapacityError,
    ResourceNotFoundError,
    ResourceUnavailableError,
)
from ..domain.history import JobExecutionRecord, WorkloadHistory
from ..domain.job import Job
from ..domain.resource import ComputeResource

logger = logging.getLogger("vm_scheduler_daemon")


class StartJobPayload(BaseModel):
    resource_id: str = Field(..., description="Compute resource ID to allocate.")


class ResumeJobPayload(BaseModel):
    resource_id: Optional[str] = Field(None, description="Optional target compute resource ID.")


class ChangePriorityPayload(BaseModel):
    priority: str = Field(..., description="New priority string ('LOW', 'MEDIUM', 'HIGH', 'CRITICAL').")


class CancelJobPayload(BaseModel):
    reason: str = Field("Cancelled by scheduler", description="Reason for cancellation.")


class FailJobPayload(BaseModel):
    failure_reason: str = Field("Workload execution failure", description="Failure reason.")


class AdvanceTimePayload(BaseModel):
    minutes: float = Field(..., gt=0, description="Simulation or advance duration in minutes.")


class CreateJobPayload(BaseModel):
    id: Optional[str] = None
    name: str
    workload_type: str = "TRAINING"
    priority: str = "MEDIUM"
    cpu_required: float = 2.0
    memory_required_gb: float = 8.0
    gpu_required: float = 0.0
    estimated_runtime_minutes: float = 60.0
    deadline: Optional[str] = None


class AddResourcePayload(BaseModel):
    id: str
    resource_type: str = "GPU_A100_80GB"
    cpu_capacity: float = 16.0
    memory_capacity_gb: float = 64.0
    gpu_capacity: float = 1.0


class ProcessTelemetry(BaseModel):
    job_id: str
    pid: Optional[int] = None
    status: str
    epoch: int = 1
    total_epochs: int = 100
    progress_pct: float = 0.0
    loss: float = 2.5
    cpu_usage_pct: float = 0.0
    memory_usage_mb: float = 0.0


class VMSchedulerDaemon:
    """Core daemon managing local VM resources, lightweight workload subprocesses,

    declarative YAML synchronization, and cluster state reconciliation.
    """

    def __init__(self, state_dir: Optional[Union[str, Path]] = None) -> None:
        self.state_dir = Path(state_dir) if state_dir else Path("/opt/ml-scheduler")
        self.jobs_file = self.state_dir / "jobs.yaml"
        self.resources_file = self.state_dir / "resources.yaml"
        self.state_file = self.state_dir / "state.yaml"

        self._lock = threading.RLock()
        self.current_time = datetime.now(timezone.utc)
        self.resources: Dict[str, ComputeResource] = {}
        self.jobs: Dict[str, Job] = {}
        self.history = WorkloadHistory()
        self.active_processes: Dict[str, Dict[str, Any]] = {}

        self._init_storage()
        self._load_state()

    def _init_storage(self) -> None:
        """Ensure state directory exists."""
        try:
            self.state_dir.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            logger.warning(f"Could not create state dir {self.state_dir}: {e}. Operating in-memory.")

    def _persist_state(self) -> None:
        """Persist current declarative state to YAML files."""
        if not self.state_dir.exists():
            return
        try:
            with self._lock:
                # Save jobs
                jobs_data = {jid: j.to_dict() for jid, j in self.jobs.items()}
                with open(self.jobs_file, "w") as f:
                    yaml.safe_dump(jobs_data, f)

                # Save resources
                res_data = {rid: r.to_dict() for rid, r in self.resources.items()}
                with open(self.resources_file, "w") as f:
                    yaml.safe_dump(res_data, f)

                # Save state summary
                state_data = {
                    "last_updated": self.current_time.isoformat(),
                    "total_jobs": len(self.jobs),
                    "running_jobs": len([j for j in self.jobs.values() if j.status == JobStatus.RUNNING]),
                    "total_resources": len(self.resources),
                }
                with open(self.state_file, "w") as f:
                    yaml.safe_dump(state_data, f)
        except Exception as e:
            logger.warning(f"Failed to persist state YAML: {e}")

    def _load_state(self) -> None:
        """Load state from YAML if present."""
        with self._lock:
            if self.resources_file.exists():
                try:
                    with open(self.resources_file, "r") as f:
                        data = yaml.safe_load(f) or {}
                        for rid, rdata in data.items():
                            self.resources[rid] = ComputeResource(
                                id=rdata["id"],
                                resource_type=ResourceType.from_value(rdata["resource_type"]),
                                cpu_capacity=rdata["cpu_capacity"],
                                memory_capacity_gb=rdata["memory_capacity_gb"],
                                gpu_capacity=rdata.get("gpu_capacity", 0.0),
                                status=ResourceStatus(rdata.get("status", "IDLE")),
                                current_job_id=rdata.get("current_job_id"),
                            )
                except Exception as e:
                    logger.warning(f"Failed to load resources.yaml: {e}")

            if self.jobs_file.exists():
                try:
                    with open(self.jobs_file, "r") as f:
                        data = yaml.safe_load(f) or {}
                        for jid, jdata in data.items():
                            self.jobs[jid] = Job.from_dict(jdata)
                except Exception as e:
                    logger.warning(f"Failed to load jobs.yaml: {e}")

    # -------------------------------------------------------------------------
    # Core Backend Operations
    # -------------------------------------------------------------------------

    def get_cluster_state(self) -> ClusterState:
        with self._lock:
            queued_ids = [j.id for j in self.jobs.values() if j.status in (JobStatus.QUEUED, JobStatus.PENDING)]
            return ClusterState(
                resources=dict(self.resources),
                jobs=dict(self.jobs),
                queue=queued_ids,
                current_time=self.current_time,
            )

    def return_cluster_state(self) -> ClusterState:
        return self.get_cluster_state()

    def get_job(self, job_id: str) -> Job:
        with self._lock:
            if job_id not in self.jobs:
                raise JobNotFoundError(f"Job '{job_id}' not found on VM daemon.")
            return self.jobs[job_id]

    def get_resource(self, resource_id: str) -> ComputeResource:
        with self._lock:
            if resource_id not in self.resources:
                raise ResourceNotFoundError(f"Compute resource '{resource_id}' not found on VM.")
            return self.resources[resource_id]

    def get_workload_history(self) -> WorkloadHistory:
        with self._lock:
            return self.history

    def add_resource(self, resource: ComputeResource) -> ComputeResource:
        with self._lock:
            self.resources[resource.id] = resource
            self._persist_state()
            return resource

    def create_job(self, **kwargs: Any) -> Job:
        with self._lock:
            job = Job(**kwargs)
            self.jobs[job.id] = job
            self._persist_state()
            return job

    def submit_job(self, job_id: str) -> Job:
        with self._lock:
            job = self.get_job(job_id)
            if job.status == JobStatus.PENDING:
                job.status = JobStatus.QUEUED
            self._persist_state()
            return job

    def start_job(self, job_id: str, resource_id: str) -> Job:
        with self._lock:
            job = self.get_job(job_id)
            resource = self.get_resource(resource_id)

            if job.status == JobStatus.RUNNING:
                raise InvalidStateTransitionError(f"Job '{job_id}' is already RUNNING.")
            if job.status.is_terminal:
                raise InvalidStateTransitionError(f"Cannot start job '{job_id}' in terminal state {job.status.value}.")

            resource.allocate_job(
                job_id=job.id,
                cpu_req=job.cpu_required,
                mem_req_gb=job.memory_required_gb,
                gpu_req=job.gpu_required,
            )

            job.status = JobStatus.RUNNING
            job.allocated_resource_id = resource.id
            if job.started_at is None:
                job.started_at = self.current_time

            # Register/spawn simulated background workload telemetry
            self._spawn_simulated_workload(job)
            self._persist_state()
            return job

    def pause_job(self, job_id: str) -> Job:
        with self._lock:
            job = self.get_job(job_id)
            if job.status != JobStatus.RUNNING:
                raise InvalidStateTransitionError(f"Cannot pause job '{job_id}' with status {job.status.value}.")

            res_id = job.allocated_resource_id
            if res_id and res_id in self.resources:
                self.resources[res_id].release_job()

            job.status = JobStatus.PAUSED
            job.allocated_resource_id = None

            # Signal/pause background process
            self._pause_simulated_workload(job_id)
            self._persist_state()
            return job

    def resume_job(self, job_id: str, resource_id: Optional[str] = None) -> Job:
        with self._lock:
            job = self.get_job(job_id)
            if job.status != JobStatus.PAUSED:
                raise InvalidStateTransitionError(f"Cannot resume job '{job_id}' with status {job.status.value}.")

            target_res: Optional[ComputeResource] = None
            if resource_id:
                target_res = self.get_resource(resource_id)
            else:
                for r in self.resources.values():
                    if r.can_accommodate(job.cpu_required, job.memory_required_gb, job.gpu_required):
                        target_res = r
                        break

            if not target_res:
                raise ResourceUnavailableError(f"No available resource to resume job '{job_id}'.")

            target_res.allocate_job(
                job_id=job.id,
                cpu_req=job.cpu_required,
                mem_req_gb=job.memory_required_gb,
                gpu_req=job.gpu_required,
            )

            job.status = JobStatus.RUNNING
            job.allocated_resource_id = target_res.id

            self._resume_simulated_workload(job_id)
            self._persist_state()
            return job

    def change_job_priority(self, job_id: str, priority: Union[JobPriority, int, str]) -> Job:
        with self._lock:
            job = self.get_job(job_id)
            prio_enum = JobPriority.from_value(priority) if not isinstance(priority, JobPriority) else priority
            job.priority = prio_enum
            self._persist_state()
            return job

    def cancel_job(self, job_id: str, reason: str = "Job cancelled") -> Job:
        with self._lock:
            job = self.get_job(job_id)
            if job.status.is_terminal:
                raise InvalidStateTransitionError(f"Cannot cancel job '{job_id}' in terminal state {job.status.value}.")

            res_id = job.allocated_resource_id
            if res_id and res_id in self.resources:
                self.resources[res_id].release_job()

            job.status = JobStatus.CANCELLED
            job.completed_at = self.current_time
            job.allocated_resource_id = None

            self._terminate_simulated_workload(job_id)
            self._persist_state()
            return job

    def complete_job(self, job_id: str) -> Job:
        with self._lock:
            job = self.get_job(job_id)
            if job.status.is_terminal:
                raise InvalidStateTransitionError(f"Cannot complete job '{job_id}' in terminal state {job.status.value}.")

            res_id = job.allocated_resource_id
            if res_id and res_id in self.resources:
                self.resources[res_id].release_job()

            job.status = JobStatus.COMPLETED
            job.completed_at = self.current_time
            job.allocated_resource_id = None
            job.elapsed_runtime_minutes = job.estimated_runtime_minutes

            history_rec = JobExecutionRecord.from_job(job=job, completed_at=self.current_time, resource_id=res_id)
            self.history.add_record(history_rec)

            self._terminate_simulated_workload(job_id)
            self._persist_state()
            return job

    def fail_job(self, job_id: str, failure_reason: str = "Workload failure") -> Job:
        with self._lock:
            job = self.get_job(job_id)
            if job.status.is_terminal:
                raise InvalidStateTransitionError(f"Cannot fail job '{job_id}' in terminal state {job.status.value}.")

            res_id = job.allocated_resource_id
            if res_id and res_id in self.resources:
                self.resources[res_id].release_job()

            job.status = JobStatus.FAILED
            job.failure_reason = failure_reason
            job.completed_at = self.current_time
            job.allocated_resource_id = None

            history_rec = JobExecutionRecord.from_job(job=job, completed_at=self.current_time, resource_id=res_id)
            self.history.add_record(history_rec)

            self._terminate_simulated_workload(job_id)
            self._persist_state()
            return job

    def advance_simulated_time(self, minutes: float) -> datetime:
        """Advance time, updating progress and auto-completing jobs."""
        with self._lock:
            from datetime import timedelta
            self.current_time += timedelta(minutes=minutes)

            for job in list(self.jobs.values()):
                if job.status == JobStatus.RUNNING:
                    job.elapsed_runtime_minutes += minutes

                    # Update telemetry
                    if job.id in self.active_processes:
                        proc = self.active_processes[job.id]
                        proc["progress_pct"] = job.progress_pct
                        proc["loss"] = max(0.01, round(proc["loss"] * 0.95, 4))
                        proc["epoch"] = min(100, int(job.progress_pct))

                    if job.elapsed_runtime_minutes >= job.estimated_runtime_minutes:
                        self.complete_job(job.id)

            self._persist_state()
            return self.current_time

    # -------------------------------------------------------------------------
    # Process Telemetry & Subprocess Reconciliation
    # -------------------------------------------------------------------------

    def _spawn_simulated_workload(self, job: Job) -> None:
        self.active_processes[job.id] = {
            "job_id": job.id,
            "status": "RUNNING",
            "epoch": 1,
            "total_epochs": 100,
            "progress_pct": job.progress_pct,
            "loss": 2.5,
            "cpu_usage_pct": min(100.0, job.cpu_required * 12.5),
            "memory_usage_mb": job.memory_required_gb * 1024.0,
            "pid": os.getpid(),
        }

    def _pause_simulated_workload(self, job_id: str) -> None:
        if job_id in self.active_processes:
            self.active_processes[job_id]["status"] = "PAUSED"
            self.active_processes[job_id]["cpu_usage_pct"] = 0.0

    def _resume_simulated_workload(self, job_id: str) -> None:
        if job_id in self.active_processes:
            job = self.jobs.get(job_id)
            self.active_processes[job_id]["status"] = "RUNNING"
            self.active_processes[job_id]["cpu_usage_pct"] = min(100.0, (job.cpu_required if job else 1.0) * 12.5)

    def _terminate_simulated_workload(self, job_id: str) -> None:
        if job_id in self.active_processes:
            self.active_processes[job_id]["status"] = "TERMINATED"
            self.active_processes[job_id]["cpu_usage_pct"] = 0.0

    def get_telemetry(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "active_processes": dict(self.active_processes),
                "timestamp": self.current_time.isoformat(),
            }


def create_vm_app(daemon: Optional[VMSchedulerDaemon] = None) -> FastAPI:
    """Create configured FastAPI application for Compute Engine VM Scheduler Daemon."""
    d = daemon if daemon is not None else VMSchedulerDaemon()
    app = FastAPI(
        title="Google Cloud Compute Engine VM ML Workload Daemon",
        description="Controlled HTTP API for local workload orchestration on Compute Engine VM.",
        version="0.7.0",
    )

    @app.get("/health")
    def health_check() -> Dict[str, str]:
        return {"status": "ok", "timestamp": d.current_time.isoformat()}

    @app.get("/api/v1/cluster/state")
    def get_cluster_state() -> Dict[str, Any]:
        return d.get_cluster_state().to_dict()

    @app.get("/api/v1/jobs")
    def list_jobs() -> List[Dict[str, Any]]:
        return [j.to_dict() for j in d.jobs.values()]

    @app.get("/api/v1/jobs/{job_id}")
    def get_job(job_id: str) -> Dict[str, Any]:
        try:
            return d.get_job(job_id).to_dict()
        except JobNotFoundError as e:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))

    @app.post("/api/v1/jobs")
    def create_and_submit_job(payload: CreateJobPayload) -> Dict[str, Any]:
        with d._lock:
            job = d.create_job(
                id=payload.id or str(uuid.uuid4()),
                name=payload.name,
                workload_type=WorkloadType.from_value(payload.workload_type),
                priority=JobPriority.from_value(payload.priority),
                cpu_required=payload.cpu_required,
                memory_required_gb=payload.memory_required_gb,
                gpu_required=payload.gpu_required,
                estimated_runtime_minutes=payload.estimated_runtime_minutes,
                deadline=datetime.fromisoformat(payload.deadline) if payload.deadline else None,
            )
            d.submit_job(job.id)
            return job.to_dict()

    @app.get("/api/v1/resources")
    def list_resources() -> List[Dict[str, Any]]:
        return [r.to_dict() for r in d.resources.values()]

    @app.get("/api/v1/resources/{resource_id}")
    def get_resource(resource_id: str) -> Dict[str, Any]:
        try:
            return d.get_resource(resource_id).to_dict()
        except ResourceNotFoundError as e:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))

    @app.post("/api/v1/resources")
    def add_resource(payload: AddResourcePayload) -> Dict[str, Any]:
        res = ComputeResource(
            id=payload.id,
            resource_type=ResourceType.from_value(payload.resource_type),
            cpu_capacity=payload.cpu_capacity,
            memory_capacity_gb=payload.memory_capacity_gb,
            gpu_capacity=payload.gpu_capacity,
        )
        d.add_resource(res)
        return res.to_dict()

    @app.post("/api/v1/jobs/{job_id}/start")
    def start_job(job_id: str, payload: StartJobPayload) -> Dict[str, Any]:
        try:
            job = d.start_job(job_id, payload.resource_id)
            return job.to_dict()
        except (JobNotFoundError, ResourceNotFoundError) as e:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
        except (InvalidStateTransitionError, ResourceCapacityError, ResourceUnavailableError) as e:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))

    @app.post("/api/v1/jobs/{job_id}/pause")
    def pause_job(job_id: str) -> Dict[str, Any]:
        try:
            job = d.pause_job(job_id)
            return job.to_dict()
        except JobNotFoundError as e:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
        except InvalidStateTransitionError as e:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))

    @app.post("/api/v1/jobs/{job_id}/resume")
    def resume_job(job_id: str, payload: Optional[ResumeJobPayload] = None) -> Dict[str, Any]:
        try:
            rid = payload.resource_id if payload else None
            job = d.resume_job(job_id, resource_id=rid)
            return job.to_dict()
        except (JobNotFoundError, ResourceNotFoundError) as e:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
        except (InvalidStateTransitionError, ResourceCapacityError, ResourceUnavailableError) as e:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))

    @app.post("/api/v1/jobs/{job_id}/priority")
    def change_job_priority(job_id: str, payload: ChangePriorityPayload) -> Dict[str, Any]:
        try:
            job = d.change_job_priority(job_id, payload.priority)
            return job.to_dict()
        except JobNotFoundError as e:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))

    @app.post("/api/v1/jobs/{job_id}/cancel")
    def cancel_job(job_id: str, payload: Optional[CancelJobPayload] = None) -> Dict[str, Any]:
        try:
            reason = payload.reason if payload else "Cancelled"
            job = d.cancel_job(job_id, reason=reason)
            return job.to_dict()
        except JobNotFoundError as e:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
        except InvalidStateTransitionError as e:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))

    @app.post("/api/v1/jobs/{job_id}/complete")
    def complete_job(job_id: str) -> Dict[str, Any]:
        try:
            job = d.complete_job(job_id)
            return job.to_dict()
        except JobNotFoundError as e:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
        except InvalidStateTransitionError as e:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))

    @app.post("/api/v1/jobs/{job_id}/fail")
    def fail_job(job_id: str, payload: Optional[FailJobPayload] = None) -> Dict[str, Any]:
        try:
            reason = payload.failure_reason if payload else "Failed"
            job = d.fail_job(job_id, failure_reason=reason)
            return job.to_dict()
        except JobNotFoundError as e:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
        except InvalidStateTransitionError as e:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))

    @app.get("/api/v1/history")
    def get_history() -> List[Dict[str, Any]]:
        return [r.to_dict() for r in d.history.get_records()]

    @app.get("/api/v1/telemetry")
    def get_telemetry() -> Dict[str, Any]:
        return d.get_telemetry()

    @app.post("/api/v1/time/advance")
    def advance_time(payload: AdvanceTimePayload) -> Dict[str, Any]:
        new_time = d.advance_simulated_time(payload.minutes)
        return {"current_time": new_time.isoformat()}

    return app
