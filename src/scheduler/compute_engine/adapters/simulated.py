"""Simulated Compute Adapter for Local ML Workload Simulation.

Mimics CPU/GPU resource consumption, latency, memory limits, and state transitions
locally without making external cloud calls.
"""

from __future__ import annotations

from datetime import datetime, timezone
import logging
import time
from typing import TYPE_CHECKING, Any, Dict, Optional

from ...domain.enums import ExecutionMode, JobStatus, ProviderType, ResourceStatus
from ...domain.exceptions import (
    InvalidStateTransitionError,
    ResourceCapacityError,
    ResourceNotFoundError,
    ResourceUnavailableError,
)
from .base import BaseComputeAdapter

if TYPE_CHECKING:
    from ...domain.job import Job
    from ...domain.resource import ComputeResource

logger = logging.getLogger("simulated_compute_adapter")


class SimulatedComputeAdapter(BaseComputeAdapter):
    """Local simulation compute adapter mimicking hardware utilization and lifecycle events."""

    def __init__(self, latency_ms: float = 0.0) -> None:
        """Initialize SimulatedComputeAdapter.

        Args:
            latency_ms: Artificial latency in milliseconds to simulate network/provisioning delay.
        """
        self.latency_ms = max(0.0, latency_ms)
        self._workload_telemetry: Dict[str, Dict[str, Any]] = {}

    def _simulate_latency(self) -> None:
        """Apply simulated execution latency if configured."""
        if self.latency_ms > 0:
            time.sleep(self.latency_ms / 1000.0)

    def allocate_node(
        self,
        node: "ComputeResource",
        job: "Job",
    ) -> Dict[str, Any]:
        """Allocate compute capacity on a target node for a workload."""
        self._simulate_latency()

        if node.status in (ResourceStatus.OFFLINE, ResourceStatus.MAINTENANCE):
            raise ResourceUnavailableError(
                f"Node '{node.id}' is unavailable with status {node.status.value}"
            )

        if node.is_occupied and node.current_job_id != job.id:
            raise ResourceUnavailableError(
                f"Node '{node.id}' is already occupied by job '{node.current_job_id}'"
            )

        # Validate capacity constraints
        if job.cpu_required > node.available_cpu:
            raise ResourceCapacityError(
                f"Insufficient CPU on node '{node.id}': required {job.cpu_required}, available {node.available_cpu}"
            )
        if job.memory_required_gb > node.available_memory_gb:
            raise ResourceCapacityError(
                f"Insufficient Memory on node '{node.id}': required {job.memory_required_gb}GB, available {node.available_memory_gb}GB"
            )
        if job.gpu_required > node.available_gpu:
            raise ResourceCapacityError(
                f"Insufficient GPU on node '{node.id}': required {job.gpu_required}, available {node.available_gpu}"
            )

        # Allocate on node domain model
        node.allocate_job(
            job_id=job.id,
            cpu_req=job.cpu_required,
            mem_req_gb=job.memory_required_gb,
            gpu_req=job.gpu_required,
        )

        # Initialize simulated workload telemetry
        self._workload_telemetry[job.id] = {
            "job_id": job.id,
            "node_id": node.id,
            "status": "RUNNING",
            "allocated_cpu": job.cpu_required,
            "allocated_memory_gb": job.memory_required_gb,
            "allocated_gpu": job.gpu_required,
            "simulated_cpu_utilization": round((job.cpu_required / node.cpu_capacity) * 100.0, 2),
            "simulated_memory_utilization": round((job.memory_required_gb / node.memory_capacity_gb) * 100.0, 2),
            "simulated_gpu_utilization": round((job.gpu_required / max(1.0, node.gpu_capacity)) * 100.0, 2) if node.gpu_capacity > 0 else 0.0,
            "allocated_at": datetime.now(timezone.utc).isoformat(),
        }

        logger.info(
            f" [SimulatedComputeAdapter] Allocated job '{job.id}' to node '{node.id}' "
            f"(CPU: {job.cpu_required}/{node.cpu_capacity}, Mem: {job.memory_required_gb}/{node.memory_capacity_gb}GB, GPU: {job.gpu_required}/{node.gpu_capacity})"
        )

        return {
            "node_id": node.id,
            "job_id": job.id,
            "status": "ALLOCATED",
            "provider_type": ProviderType.SIMULATED.value,
            "execution_mode": ExecutionMode.SIMULATED.value,
            "metrics": self._workload_telemetry[job.id],
        }

    def execute_workload(
        self,
        job_id: str,
        node_id: str,
        job: Optional["Job"] = None,
        node: Optional["ComputeResource"] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Execute or progress simulated workload execution."""
        self._simulate_latency()

        telemetry = self._workload_telemetry.get(job_id, {})
        telemetry.update({
            "job_id": job_id,
            "node_id": node_id,
            "status": "RUNNING",
            "last_heartbeat": datetime.now(timezone.utc).isoformat(),
            "execution_mode": ExecutionMode.SIMULATED.value,
        })

        if job is not None:
            telemetry["progress_pct"] = getattr(job, "progress_pct", 0.0)
            telemetry["elapsed_minutes"] = getattr(job, "elapsed_runtime_minutes", 0.0)

        self._workload_telemetry[job_id] = telemetry
        logger.info(f" [SimulatedComputeAdapter] Executing workload '{job_id}' on node '{node_id}'")

        return {
            "job_id": job_id,
            "node_id": node_id,
            "status": "RUNNING",
            "telemetry": telemetry,
            "provider_type": ProviderType.SIMULATED.value,
        }

    def get_node_status(
        self,
        node_id: str,
        node: Optional["ComputeResource"] = None,
    ) -> Dict[str, Any]:
        """Query real-time simulated hardware status and utilization telemetry."""
        if node is not None:
            return {
                "node_id": node.id,
                "status": node.status.value,
                "is_available": node.is_available,
                "is_occupied": node.is_occupied,
                "current_job_id": node.current_job_id,
                "cpu_capacity": node.cpu_capacity,
                "memory_capacity_gb": node.memory_capacity_gb,
                "gpu_capacity": node.gpu_capacity,
                "cpu_utilization": node.cpu_utilization,
                "memory_utilization": node.memory_utilization,
                "gpu_utilization": node.gpu_utilization,
                "allocated_cpu": node.allocated_cpu,
                "allocated_memory_gb": node.allocated_memory_gb,
                "allocated_gpu": node.allocated_gpu,
                "available_cpu": node.available_cpu,
                "available_memory_gb": node.available_memory_gb,
                "available_gpu": node.available_gpu,
                "provider_type": ProviderType.SIMULATED.value,
                "execution_mode": ExecutionMode.SIMULATED.value,
            }

        return {
            "node_id": node_id,
            "status": "IDLE",
            "provider_type": ProviderType.SIMULATED.value,
            "execution_mode": ExecutionMode.SIMULATED.value,
        }

    def release_node(
        self,
        node_id: str,
        job_id: Optional[str] = None,
        node: Optional["ComputeResource"] = None,
    ) -> Dict[str, Any]:
        """Release allocated compute capacity and free the simulated node."""
        self._simulate_latency()

        if node is not None:
            node.release_job()

        if job_id and job_id in self._workload_telemetry:
            self._workload_telemetry[job_id]["status"] = "RELEASED"

        logger.info(f" [SimulatedComputeAdapter] Released node '{node_id}' (job: {job_id})")

        return {
            "node_id": node_id,
            "job_id": job_id,
            "status": "RELEASED",
            "provider_type": ProviderType.SIMULATED.value,
        }

    def pause_workload(
        self,
        job_id: str,
        node_id: str,
        job: Optional["Job"] = None,
        node: Optional["ComputeResource"] = None,
    ) -> Dict[str, Any]:
        """Pause a running workload on the simulated node."""
        self._simulate_latency()

        if node is not None:
            node.release_job()

        if job_id in self._workload_telemetry:
            self._workload_telemetry[job_id]["status"] = "PAUSED"

        logger.info(f"⏸️ [SimulatedComputeAdapter] Paused job '{job_id}' on node '{node_id}'")

        return {
            "job_id": job_id,
            "node_id": node_id,
            "status": "PAUSED",
            "provider_type": ProviderType.SIMULATED.value,
        }

    def resume_workload(
        self,
        job_id: str,
        node_id: str,
        job: Optional["Job"] = None,
        node: Optional["ComputeResource"] = None,
    ) -> Dict[str, Any]:
        """Resume a paused workload on the simulated node."""
        self._simulate_latency()

        if node is not None and job is not None:
            if node.current_job_id != job.id:
                node.allocate_job(
                    job_id=job.id,
                    cpu_req=job.cpu_required,
                    mem_req_gb=job.memory_required_gb,
                    gpu_req=job.gpu_required,
                )

        if job_id in self._workload_telemetry:
            self._workload_telemetry[job_id]["status"] = "RUNNING"

        logger.info(f"▶️ [SimulatedComputeAdapter] Resumed job '{job_id}' on node '{node_id}'")

        return {
            "job_id": job_id,
            "node_id": node_id,
            "status": "RUNNING",
            "provider_type": ProviderType.SIMULATED.value,
        }

    def cancel_workload(
        self,
        job_id: str,
        node_id: str,
        reason: str = "Workload cancelled",
        job: Optional["Job"] = None,
        node: Optional["ComputeResource"] = None,
    ) -> Dict[str, Any]:
        """Cancel an active simulated workload."""
        self._simulate_latency()

        if node is not None:
            node.release_job()

        if job_id in self._workload_telemetry:
            self._workload_telemetry[job_id]["status"] = "CANCELLED"
            self._workload_telemetry[job_id]["cancellation_reason"] = reason

        logger.info(f"🛑 [SimulatedComputeAdapter] Cancelled job '{job_id}' on node '{node_id}': {reason}")

        return {
            "job_id": job_id,
            "node_id": node_id,
            "status": "CANCELLED",
            "reason": reason,
            "provider_type": ProviderType.SIMULATED.value,
        }
