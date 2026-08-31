"""Abstract Base Compute Adapter for Dynamic ML Workload Scheduling.

Defines standard lifecycle operations for heterogeneous compute backends:
- allocate_node()
- execute_workload(job_id, node_id)
- get_node_status(node_id)
- release_node(node_id, job_id)
- pause_workload(job_id, node_id)
- resume_workload(job_id, node_id)
- cancel_workload(job_id, node_id)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Dict, List, Optional

if TYPE_CHECKING:
    from ...domain.job import Job
    from ...domain.resource import ComputeResource


class BaseComputeAdapter(ABC):
    """Abstract interface defining standard lifecycle operations for compute providers."""

    @abstractmethod
    def allocate_node(
        self,
        node: "ComputeResource",
        job: "Job",
    ) -> Dict[str, Any]:
        """Allocate compute capacity on a target node for a workload.

        Args:
            node: The ComputeResource node to allocate.
            job: The Job workload requesting allocation.

        Returns:
            Dictionary containing allocation confirmation, allocated metrics, and status.
        """
        pass

    @abstractmethod
    def execute_workload(
        self,
        job_id: str,
        node_id: str,
        job: Optional["Job"] = None,
        node: Optional["ComputeResource"] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Execute or trigger workload execution on the designated node.

        Args:
            job_id: Unique identifier of the job to execute.
            node_id: Unique identifier of the node running the job.
            job: Optional Job domain object.
            node: Optional ComputeResource domain object.

        Returns:
            Dictionary containing workload execution details and process telemetry.
        """
        pass

    @abstractmethod
    def get_node_status(
        self,
        node_id: str,
        node: Optional["ComputeResource"] = None,
    ) -> Dict[str, Any]:
        """Query real-time hardware status and utilization telemetry for a compute node.

        Args:
            node_id: Unique identifier of the compute node.
            node: Optional local ComputeResource instance.

        Returns:
            Dictionary containing status, cpu_utilization, memory_utilization, gpu_utilization, etc.
        """
        pass

    @abstractmethod
    def release_node(
        self,
        node_id: str,
        job_id: Optional[str] = None,
        node: Optional["ComputeResource"] = None,
    ) -> Dict[str, Any]:
        """Release allocated compute capacity and free the node.

        Args:
            node_id: Unique identifier of the compute node.
            job_id: Optional identifier of the job being released.
            node: Optional local ComputeResource instance.

        Returns:
            Dictionary confirming release.
        """
        pass

    @abstractmethod
    def pause_workload(
        self,
        job_id: str,
        node_id: str,
        job: Optional["Job"] = None,
        node: Optional["ComputeResource"] = None,
    ) -> Dict[str, Any]:
        """Pause a running workload on the compute node.

        Args:
            job_id: Identifier of the job to pause.
            node_id: Identifier of the compute node.
            job: Optional Job instance.
            node: Optional ComputeResource instance.

        Returns:
            Dictionary confirming pause and freed resources.
        """
        pass

    @abstractmethod
    def resume_workload(
        self,
        job_id: str,
        node_id: str,
        job: Optional["Job"] = None,
        node: Optional["ComputeResource"] = None,
    ) -> Dict[str, Any]:
        """Resume a paused workload on the compute node.

        Args:
            job_id: Identifier of the job to resume.
            node_id: Target compute node identifier.
            job: Optional Job instance.
            node: Optional ComputeResource instance.

        Returns:
            Dictionary confirming workload resumption.
        """
        pass

    @abstractmethod
    def cancel_workload(
        self,
        job_id: str,
        node_id: str,
        reason: str = "Workload cancelled",
        job: Optional["Job"] = None,
        node: Optional["ComputeResource"] = None,
    ) -> Dict[str, Any]:
        """Cancel an active workload and terminate its compute processes.

        Args:
            job_id: Identifier of the job to cancel.
            node_id: Target compute node identifier.
            reason: Cancellation explanation.
            job: Optional Job instance.
            node: Optional ComputeResource instance.

        Returns:
            Dictionary confirming cancellation.
        """
        pass
