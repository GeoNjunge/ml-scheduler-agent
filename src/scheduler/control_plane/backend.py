"""Backend abstraction protocol for the scheduler control plane."""

from datetime import datetime
from typing import Dict, List, Optional, Protocol, Union, runtime_checkable

from ..domain.cluster import ClusterState
from ..domain.enums import JobPriority
from ..domain.history import WorkloadHistory
from ..domain.job import Job
from ..domain.resource import ComputeResource


@runtime_checkable
class ClusterBackend(Protocol):
    """Protocol defining the interface for compute cluster backends.

    Allows the control plane to interact interchangeably with the local ClusterSimulator
    or a future cloud adapter (e.g., Google Cloud Compute Engine, GKE).
    """

    @property
    def current_time(self) -> datetime:
        """Current cluster time."""
        ...

    def get_cluster_state(self) -> ClusterState:
        """Retrieve current cluster snapshot."""
        ...

    def return_cluster_state(self) -> ClusterState:
        """Alias for get_cluster_state."""
        ...

    def get_job(self, job_id: str) -> Job:
        """Retrieve job by ID."""
        ...

    def get_resource(self, resource_id: str) -> ComputeResource:
        """Retrieve resource by ID."""
        ...

    def get_workload_history(self) -> WorkloadHistory:
        """Retrieve workload execution history."""
        ...

    def start_job(self, job_id: str, resource_id: str) -> Job:
        """Start a job on a resource."""
        ...

    def pause_job(self, job_id: str) -> Job:
        """Pause a running job."""
        ...

    def resume_job(self, job_id: str, resource_id: Optional[str] = None) -> Job:
        """Resume a paused job."""
        ...

    def change_job_priority(self, job_id: str, priority: Union[JobPriority, int, str]) -> Job:
        """Update job priority."""
        ...

    def cancel_job(self, job_id: str, reason: str = "Job cancelled") -> Job:
        """Cancel an active job."""
        ...

    def complete_job(self, job_id: str) -> Job:
        """Mark a job completed."""
        ...

    def fail_job(self, job_id: str, failure_reason: str = "Workload failure") -> Job:
        """Mark a job failed."""
        ...
