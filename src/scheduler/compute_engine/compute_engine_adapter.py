"""Google Cloud Compute Engine VM Workload Adapter.

Implements the ClusterBackend protocol to communicate with the remote or local
Compute Engine VM scheduler daemon via controlled REST API over HTTP/HTTPS.

Enables seamless switching between ClusterSimulator and ComputeEngineAdapter with
ZERO changes to the deterministic scheduler, agent reasoning, or workflows.
"""

from __future__ import annotations

from datetime import datetime, timezone
import logging
from typing import Any, Dict, List, Optional, Sequence, Union

import httpx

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

logger = logging.getLogger("compute_engine_adapter")


class ComputeEngineAdapter:
    """Compute Engine VM Workload Adapter implementing the ClusterBackend protocol."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080",
        auth_token: Optional[str] = None,
        timeout: float = 10.0,
        app: Optional[Any] = None,
    ) -> None:
        """Initialize ComputeEngineAdapter.

        Args:
            base_url: Base URL of the Compute Engine VM daemon API.
            auth_token: Optional bearer token / API key.
            timeout: HTTP request timeout in seconds.
            app: Optional FastAPI/ASGI application for in-process testing.
        """
        self.base_url = base_url.rstrip("/")
        self.auth_token = auth_token
        self.timeout = timeout

        headers = {"Content-Type": "application/json"}
        if auth_token:
            headers["Authorization"] = f"Bearer {auth_token}"

        if app is not None:
            # Direct TestClient for in-process sync ASGI testing
            from starlette.testclient import TestClient
            self.client = TestClient(
                app=app,
                base_url=self.base_url,
                headers=headers,
            )
        else:
            self.client = httpx.Client(
                base_url=self.base_url,
                headers=headers,
                timeout=self.timeout,
            )

    def close(self) -> None:
        """Close the underlying HTTP client session."""
        self.client.close()

    def __enter__(self) -> "ComputeEngineAdapter":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    # -------------------------------------------------------------------------
    # Response Translation Helpers
    # -------------------------------------------------------------------------

    def _handle_error_response(self, response: httpx.Response, entity_type: str = "Entity", entity_id: str = "") -> None:
        """Parse HTTP error status and raise corresponding domain exception."""
        try:
            detail = response.json().get("detail", response.text)
        except Exception:
            detail = response.text

        detail_str = str(detail)
        lowered = detail_str.lower()

        if response.status_code == 404:
            if "job" in lowered or entity_type.lower() == "job":
                raise JobNotFoundError(detail_str)
            if "resource" in lowered or entity_type.lower() == "resource":
                raise ResourceNotFoundError(detail_str)
            raise ResourceNotFoundError(detail_str)

        if response.status_code == 400:
            if "capacity" in lowered:
                raise ResourceCapacityError(detail_str)
            if "unavailable" in lowered or "already occupied" in lowered:
                raise ResourceUnavailableError(detail_str)
            if "transition" in lowered or "state" in lowered or "terminal" in lowered:
                raise InvalidStateTransitionError(detail_str)
            raise InvalidStateTransitionError(detail_str)

        response.raise_for_status()

    def _parse_job(self, data: Dict[str, Any]) -> Job:
        """Construct domain Job from response dictionary."""
        return Job.from_dict(data)

    def _parse_resource(self, data: Dict[str, Any]) -> ComputeResource:
        """Construct domain ComputeResource from response dictionary."""
        return ComputeResource(
            id=data["id"],
            resource_type=ResourceType.from_value(data["resource_type"]),
            cpu_capacity=data["cpu_capacity"],
            memory_capacity_gb=data["memory_capacity_gb"],
            gpu_capacity=data.get("gpu_capacity", 0.0),
            cpu_utilization=data.get("cpu_utilization", 0.0),
            memory_utilization=data.get("memory_utilization", 0.0),
            gpu_utilization=data.get("gpu_utilization", 0.0),
            status=ResourceStatus(data.get("status", "IDLE")),
            current_job_id=data.get("current_job_id"),
            allocated_cpu=data.get("allocated_cpu", 0.0),
            allocated_memory_gb=data.get("allocated_memory_gb", 0.0),
            allocated_gpu=data.get("allocated_gpu", 0.0),
        )

    # -------------------------------------------------------------------------
    # ClusterBackend Protocol Methods
    # -------------------------------------------------------------------------

    @property
    def current_time(self) -> datetime:
        """Fetch current point-in-time from the VM daemon."""
        resp = self.client.get("/health")
        if resp.status_code == 200:
            ts_str = resp.json().get("timestamp")
            if ts_str:
                return datetime.fromisoformat(ts_str)
        return datetime.now(timezone.utc)

    def get_cluster_state(self) -> ClusterState:
        """Retrieve full cluster snapshot from VM daemon."""
        resp = self.client.get("/api/v1/cluster/state")
        if resp.status_code != 200:
            self._handle_error_response(resp)
        data = resp.json()

        resources = {rid: self._parse_resource(rdata) for rid, rdata in data.get("resources", {}).items()}
        jobs = {jid: self._parse_job(jdata) for jid, jdata in data.get("jobs", {}).items()}
        curr_time = datetime.fromisoformat(data["current_time"]) if "current_time" in data else datetime.now(timezone.utc)
        return ClusterState(
            resources=resources,
            jobs=jobs,
            queue=data.get("queue", []),
            current_time=curr_time,
        )

    def return_cluster_state(self) -> ClusterState:
        return self.get_cluster_state()

    def get_job(self, job_id: str) -> Job:
        """Retrieve job by ID from VM daemon."""
        resp = self.client.get(f"/api/v1/jobs/{job_id}")
        if resp.status_code != 200:
            self._handle_error_response(resp, entity_type="job", entity_id=job_id)
        return self._parse_job(resp.json())

    def get_resource(self, resource_id: str) -> ComputeResource:
        """Retrieve compute resource by ID from VM daemon."""
        resp = self.client.get(f"/api/v1/resources/{resource_id}")
        if resp.status_code != 200:
            self._handle_error_response(resp, entity_type="resource", entity_id=resource_id)
        return self._parse_resource(resp.json())

    def get_workload_history(self) -> WorkloadHistory:
        """Retrieve historical execution records from VM daemon."""
        resp = self.client.get("/api/v1/history")
        if resp.status_code != 200:
            self._handle_error_response(resp)
        history = WorkloadHistory()
        for item in resp.json():
            rec = JobExecutionRecord.from_dict(item)
            history.add_record(rec)
        return history

    def start_job(self, job_id: str, resource_id: str) -> Job:
        """Allocate resource and start workload on the VM daemon."""
        resp = self.client.post(f"/api/v1/jobs/{job_id}/start", json={"resource_id": resource_id})
        if resp.status_code != 200:
            self._handle_error_response(resp, entity_type="job", entity_id=job_id)
        return self._parse_job(resp.json())

    def pause_job(self, job_id: str) -> Job:
        """Pause running workload on the VM daemon, releasing compute node."""
        resp = self.client.post(f"/api/v1/jobs/{job_id}/pause")
        if resp.status_code != 200:
            self._handle_error_response(resp, entity_type="job", entity_id=job_id)
        return self._parse_job(resp.json())

    def resume_job(self, job_id: str, resource_id: Optional[str] = None) -> Job:
        """Resume paused workload on the VM daemon."""
        payload = {"resource_id": resource_id} if resource_id else {}
        resp = self.client.post(f"/api/v1/jobs/{job_id}/resume", json=payload)
        if resp.status_code != 200:
            self._handle_error_response(resp, entity_type="job", entity_id=job_id)
        return self._parse_job(resp.json())

    def change_job_priority(self, job_id: str, priority: Union[JobPriority, int, str]) -> Job:
        """Update job priority on the VM daemon."""
        prio_str = priority.name if isinstance(priority, JobPriority) else str(priority)
        resp = self.client.post(f"/api/v1/jobs/{job_id}/priority", json={"priority": prio_str})
        if resp.status_code != 200:
            self._handle_error_response(resp, entity_type="job", entity_id=job_id)
        return self._parse_job(resp.json())

    def cancel_job(self, job_id: str, reason: str = "Job cancelled") -> Job:
        """Cancel workload on the VM daemon."""
        resp = self.client.post(f"/api/v1/jobs/{job_id}/cancel", json={"reason": reason})
        if resp.status_code != 200:
            self._handle_error_response(resp, entity_type="job", entity_id=job_id)
        return self._parse_job(resp.json())

    def complete_job(self, job_id: str) -> Job:
        """Mark workload completed on the VM daemon."""
        resp = self.client.post(f"/api/v1/jobs/{job_id}/complete")
        if resp.status_code != 200:
            self._handle_error_response(resp, entity_type="job", entity_id=job_id)
        return self._parse_job(resp.json())

    def fail_job(self, job_id: str, failure_reason: str = "Workload failure") -> Job:
        """Mark workload failed on the VM daemon."""
        resp = self.client.post(f"/api/v1/jobs/{job_id}/fail", json={"failure_reason": failure_reason})
        if resp.status_code != 200:
            self._handle_error_response(resp, entity_type="job", entity_id=job_id)
        return self._parse_job(resp.json())

    def advance_simulated_time(self, minutes: float) -> datetime:
        """Advance time on the VM daemon."""
        resp = self.client.post("/api/v1/time/advance", json={"minutes": minutes})
        if resp.status_code != 200:
            self._handle_error_response(resp)
        return datetime.fromisoformat(resp.json()["current_time"])

    # -------------------------------------------------------------------------
    # Convenience & Management Methods
    # -------------------------------------------------------------------------

    def add_resource(self, resource: ComputeResource) -> ComputeResource:
        """Add resource to VM daemon."""
        payload = {
            "id": resource.id,
            "resource_type": resource.resource_type.value,
            "cpu_capacity": resource.cpu_capacity,
            "memory_capacity_gb": resource.memory_capacity_gb,
            "gpu_capacity": resource.gpu_capacity,
        }
        resp = self.client.post("/api/v1/resources", json=payload)
        if resp.status_code != 200:
            self._handle_error_response(resp, entity_type="resource", entity_id=resource.id)
        return self._parse_resource(resp.json())

    def create_job(self, **kwargs: Any) -> Job:
        """Create job on VM daemon."""
        # Convert Job object or parameters to payload
        deadline = kwargs.get("deadline")
        deadline_str = deadline.isoformat() if isinstance(deadline, datetime) else deadline
        prio = kwargs.get("priority", JobPriority.MEDIUM)
        prio_str = prio.name if isinstance(prio, JobPriority) else str(prio)
        wtype = kwargs.get("workload_type", WorkloadType.TRAINING)
        wtype_str = wtype.value if isinstance(wtype, WorkloadType) else str(wtype)

        payload = {
            "id": kwargs.get("id"),
            "name": kwargs.get("name", f"job-{kwargs.get('id', 'unnamed')}"),
            "workload_type": wtype_str,
            "priority": prio_str,
            "cpu_required": kwargs.get("cpu_required", 2.0),
            "memory_required_gb": kwargs.get("memory_required_gb", 8.0),
            "gpu_required": kwargs.get("gpu_required", 0.0),
            "estimated_runtime_minutes": kwargs.get("estimated_runtime_minutes", 60.0),
            "deadline": deadline_str,
        }
        resp = self.client.post("/api/v1/jobs", json=payload)
        if resp.status_code != 200:
            self._handle_error_response(resp)
        return self._parse_job(resp.json())

    def submit_job(self, job_id: str) -> Job:
        """Submit job (on VM daemon create_and_submit_job already queues it, or returns the job)."""
        return self.get_job(job_id)

    def inspect_jobs(
        self,
        status: Optional[Union[JobStatus, str]] = None,
        priority: Optional[Union[JobPriority, int, str]] = None,
    ) -> List[Job]:
        """Inspect all jobs on VM daemon."""
        resp = self.client.get("/api/v1/jobs")
        if resp.status_code != 200:
            self._handle_error_response(resp)
        jobs = [self._parse_job(j) for j in resp.json()]
        if status:
            status_enum = JobStatus(status) if isinstance(status, str) else status
            jobs = [j for j in jobs if j.status == status_enum]
        if priority:
            prio_enum = JobPriority.from_value(priority)
            jobs = [j for j in jobs if j.priority == prio_enum]
        return jobs

    def inspect_resources(self) -> List[ComputeResource]:
        """Inspect all compute resources on VM daemon."""
        resp = self.client.get("/api/v1/resources")
        if resp.status_code != 200:
            self._handle_error_response(resp)
        return [self._parse_resource(r) for r in resp.json()]

    def report_utilization(self) -> Dict[str, Any]:
        """Report cluster utilization and live telemetry from the VM daemon."""
        resp = self.client.get("/api/v1/telemetry")
        if resp.status_code != 200:
            self._handle_error_response(resp)
        return resp.json()
