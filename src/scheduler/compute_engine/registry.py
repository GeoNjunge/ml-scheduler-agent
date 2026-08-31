"""Dynamic Compute Registry and Execution Router.

Decouples compute node definitions from hardcoded configurations and direct cloud SDKs.
Provides dynamic runtime registration of compute node specs, hierarchical execution
mode toggling (SIMULATED vs REAL_GCP), and lifecycle routing to compute adapters.
"""

from __future__ import annotations

from datetime import datetime, timezone
import logging
from typing import Any, Callable, Dict, List, Optional, Sequence, Union
import uuid

from pydantic import BaseModel, Field

from ..domain.cluster import ClusterState
from ..domain.enums import (
    EventType,
    ExecutionMode,
    JobPriority,
    JobStatus,
    ProviderType,
    ResourceStatus,
    ResourceType,
    WorkloadType,
)
from ..domain.events import Event
from ..domain.exceptions import (
    InvalidStateTransitionError,
    JobNotFoundError,
    ResourceCapacityError,
    ResourceNotFoundError,
    ResourceUnavailableError,
    ValidationError,
)
from ..domain.history import JobExecutionRecord, WorkloadHistory
from ..domain.job import Job
from ..domain.resource import ComputeResource
from .adapters.base import BaseComputeAdapter
from .adapters.gcp import GCPComputeAdapter
from .adapters.simulated import SimulatedComputeAdapter

logger = logging.getLogger("compute_registry")


class ComputeNodeSpec(BaseModel):
    """Declarative specification for registering or updating a dynamic compute node."""

    node_id: str = Field(..., description="Unique compute node identifier.")
    gpu_type: Optional[str] = Field(
        default="CPU_STANDARD",
        description="GPU/Accelerator type (e.g., GPU_A100_80GB, GPU_V100_32GB, GPU_T4_16GB, CPU_STANDARD).",
    )
    vram_gb: float = Field(default=0.0, ge=0.0, description="VRAM capacity in gigabytes.")
    cpu_cores: float = Field(default=4.0, gt=0.0, description="Allocatable CPU cores.")
    memory_gb: float = Field(default=16.0, gt=0.0, description="System RAM in gigabytes.")
    status: str = Field(
        default="IDLE",
        description="Node status: IDLE, BUSY, PAUSED, OFFLINE, MAINTENANCE, SPIKED.",
    )
    provider_type: str = Field(
        default="GCP",
        description="Provider type: GCP or SIMULATED.",
    )
    execution_mode: Optional[str] = Field(
        default=None,
        description="Optional execution mode override (REAL_GCP or SIMULATED). Defaults to global mode.",
    )

    def to_compute_resource(self) -> ComputeResource:
        """Convert specification into domain ComputeResource."""
        # Derive GPU capacity
        gpu_cap = 1.0 if (self.vram_gb > 0 or "GPU" in (self.gpu_type or "").upper()) else 0.0
        r_type = ResourceType.from_value(self.gpu_type) if self.gpu_type else ResourceType.CPU_STANDARD
        p_type = ProviderType.from_value(self.provider_type)
        e_mode = (
            ExecutionMode.from_value(self.execution_mode)
            if self.execution_mode
            else (ExecutionMode.REAL_GCP if p_type == ProviderType.GCP else ExecutionMode.SIMULATED)
        )

        return ComputeResource(
            id=self.node_id,
            resource_type=r_type,
            cpu_capacity=float(self.cpu_cores),
            memory_capacity_gb=float(self.memory_gb),
            gpu_capacity=gpu_cap,
            status=ResourceStatus.from_value(self.status),
            provider_type=p_type,
            execution_mode=e_mode,
            vram_gb=float(self.vram_gb),
            cpu_cores=float(self.cpu_cores),
        )



class ComputeRegistry:
    """Dynamic compute registry service storing nodes and routing workload execution."""

    def __init__(
        self,
        global_execution_mode: Union[ExecutionMode, str] = ExecutionMode.REAL_GCP,
        simulated_adapter: Optional[SimulatedComputeAdapter] = None,
        gcp_adapter: Optional[GCPComputeAdapter] = None,
        start_time: Optional[datetime] = None,
        **kwargs: Any,
    ) -> None:
        """Initialize ComputeRegistry.

        Args:
            global_execution_mode: Default cluster-wide execution mode (REAL_GCP or SIMULATED).
            simulated_adapter: Custom or default SimulatedComputeAdapter.
            gcp_adapter: Custom or default GCPComputeAdapter.
            start_time: Starting point-in-time for the cluster clock.
            **kwargs: Extra arguments for backend extensibility.
        """
        self.global_execution_mode: ExecutionMode = (
            ExecutionMode.from_value(global_execution_mode)
            if isinstance(global_execution_mode, str)
            else global_execution_mode
        )
        self.simulated_adapter: BaseComputeAdapter = simulated_adapter or SimulatedComputeAdapter()
        self.gcp_adapter: BaseComputeAdapter = gcp_adapter or GCPComputeAdapter()



        self._nodes: Dict[str, ComputeResource] = {}
        self._jobs: Dict[str, Job] = {}
        self._queue: List[str] = []
        self._events: List[Event] = []
        self._history: WorkloadHistory = WorkloadHistory()
        self._event_subscribers: List[Callable[[Event], None]] = []
        self._current_time: datetime = (
            start_time if start_time is not None else datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
        )

    # -------------------------------------------------------------------------
    # Execution Mode Toggling (Requirement 3 & 4)
    # -------------------------------------------------------------------------

    def set_execution_mode(
        self,
        mode: Union[ExecutionMode, str],
        node_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Toggle execution mode globally or for a specific compute node.

        Args:
            mode: Desired execution mode ('SIMULATED' or 'REAL_GCP' / 'GCP').
            node_id: Optional target node ID. If None, sets global execution mode and
                     updates all nodes that do not have custom overrides.

        Returns:
            Dictionary summary of mode change.
        """
        parsed_mode = ExecutionMode.from_value(mode)

        if node_id:
            node = self.get_node(node_id)
            node.execution_mode = parsed_mode
            if parsed_mode == ExecutionMode.REAL_GCP:
                node.provider_type = ProviderType.GCP
            else:
                node.provider_type = ProviderType.SIMULATED

            logger.info(f"🔄 Set node '{node_id}' execution mode to '{parsed_mode.value}'")
            return {
                "scope": "node",
                "node_id": node_id,
                "execution_mode": parsed_mode.value,
                "provider_type": node.provider_type.value,
            }

        # Global mode update
        self.global_execution_mode = parsed_mode
        for node in self._nodes.values():
            node.execution_mode = parsed_mode
            if parsed_mode == ExecutionMode.REAL_GCP:
                node.provider_type = ProviderType.GCP
            else:
                node.provider_type = ProviderType.SIMULATED

        logger.info(f"🔄 Set global execution mode to '{parsed_mode.value}' across all {len(self._nodes)} nodes")
        return {
            "scope": "global",
            "execution_mode": parsed_mode.value,
            "nodes_updated": len(self._nodes),
        }

    def get_execution_mode(self, node_id: Optional[str] = None) -> ExecutionMode:
        """Get effective execution mode for a node or global default."""
        if node_id and node_id in self._nodes:
            return self._nodes[node_id].execution_mode
        return self.global_execution_mode

    def get_adapter_for_node(self, node: Union[ComputeResource, str]) -> BaseComputeAdapter:
        """Resolve the compute adapter for a node based on its effective execution mode."""
        if isinstance(node, str):
            node_obj = self.get_node(node)
        else:
            node_obj = node

        mode = node_obj.execution_mode or self.global_execution_mode
        if mode == ExecutionMode.REAL_GCP:
            return self.gcp_adapter
        return self.simulated_adapter

    # -------------------------------------------------------------------------
    # Dynamic Node Registration & Queries (Requirement 2 & 4)
    # -------------------------------------------------------------------------

    def register_node(
        self,
        node_or_spec: Union[ComputeNodeSpec, ComputeResource, Dict[str, Any]],
    ) -> ComputeResource:
        """Register or dynamically add a new compute node spec at runtime without hardcoding.

        Args:
            node_or_spec: ComputeNodeSpec, domain ComputeResource, or raw dictionary.

        Returns:
            The registered ComputeResource instance.
        """
        if isinstance(node_or_spec, ComputeNodeSpec):
            resource = node_or_spec.to_compute_resource()
        elif isinstance(node_or_spec, ComputeResource):
            resource = node_or_spec
        elif isinstance(node_or_spec, dict):
            # Check if dict matches ComputeNodeSpec or ComputeResource
            if "node_id" in node_or_spec and "gpu_type" in node_or_spec:
                spec = ComputeNodeSpec(**node_or_spec)
                resource = spec.to_compute_resource()
            else:
                resource = ComputeResource.from_dict(node_or_spec)
        else:
            raise ValidationError(f"Unsupported node specification type: {type(node_or_spec)}")

        # Inherit global execution mode if not specified
        if isinstance(node_or_spec, ComputeNodeSpec) and node_or_spec.execution_mode is None:
            resource.execution_mode = self.global_execution_mode
        elif isinstance(node_or_spec, dict) and "execution_mode" not in node_or_spec:
            resource.execution_mode = self.global_execution_mode
        elif not getattr(resource, "execution_mode", None):
            resource.execution_mode = self.global_execution_mode


        self._nodes[resource.id] = resource
        logger.info(
            f" Registered dynamic compute node '{resource.id}' "
            f"({resource.resource_type.value}, CPU: {resource.cpu_capacity}, RAM: {resource.memory_capacity_gb}GB, "
            f"GPU: {resource.gpu_capacity}, Provider: {resource.provider_type.value}, Mode: {resource.execution_mode.value})"
        )
        return resource

    def unregister_node(self, node_id: str) -> bool:
        """Remove a compute node from the registry."""
        if node_id not in self._nodes:
            raise ResourceNotFoundError(f"Compute node '{node_id}' not found in registry.")

        node = self._nodes[node_id]
        if node.is_occupied:
            raise ResourceUnavailableError(
                f"Cannot unregister node '{node_id}': Currently occupied by job '{node.current_job_id}'"
            )

        del self._nodes[node_id]
        logger.info(f"🗑️ Unregistered compute node '{node_id}' from registry.")
        return True

    def get_node(self, node_id: str) -> ComputeResource:
        """Retrieve a registered compute node by ID."""
        if node_id not in self._nodes:
            raise ResourceNotFoundError(f"Compute node '{node_id}' not found in registry.")
        return self._nodes[node_id]

    def get_resource(self, resource_id: str) -> ComputeResource:
        """Alias for get_node to fulfill ClusterBackend protocol."""
        return self.get_node(resource_id)

    def add_resource(self, resource: ComputeResource) -> ComputeResource:
        """Alias for register_node to fulfill ClusterSimulator/Backend compatibility."""
        return self.register_node(resource)

    def list_nodes(self) -> List[ComputeResource]:
        """List all registered compute nodes."""
        return list(self._nodes.values())

    def update_node(self, node_id: str, **kwargs: Any) -> ComputeResource:
        """Update node status or capacity dynamically."""
        node = self.get_node(node_id)
        for key, val in kwargs.items():
            if hasattr(node, key):
                setattr(node, key, val)
        return node

    # -------------------------------------------------------------------------
    # ClusterBackend Protocol & Lifecycle Operations (Requirement 1 & 5)
    # -------------------------------------------------------------------------

    @property
    def current_time(self) -> datetime:
        """Current cluster time."""
        return self._current_time

    @current_time.setter
    def current_time(self, val: datetime) -> None:
        self._current_time = val

    def get_cluster_state(self) -> ClusterState:
        """Construct full point-in-time cluster snapshot."""
        return ClusterState(
            current_time=self._current_time,
            resources=dict(self._nodes),
            jobs=dict(self._jobs),
            queue=list(self._queue),
        )

    def return_cluster_state(self) -> ClusterState:
        """Alias for get_cluster_state."""
        return self.get_cluster_state()

    def get_job(self, job_id: str) -> Job:
        """Retrieve job by ID."""
        if job_id not in self._jobs:
            raise JobNotFoundError(f"Job '{job_id}' not found in registry.")
        return self._jobs[job_id]

    def create_job(
        self,
        name: str,
        workload_type: Union[WorkloadType, str],
        priority: Union[JobPriority, int, str] = JobPriority.MEDIUM,
        cpu_required: float = 1.0,
        memory_required_gb: float = 4.0,
        gpu_required: float = 0.0,
        estimated_runtime_minutes: float = 60.0,
        deadline: Optional[datetime] = None,
        id: Optional[str] = None,
    ) -> Job:
        """Create a new job and register in PENDING status."""
        job_id = id or f"job-{uuid.uuid4().hex[:8]}"
        if job_id in self._jobs:
            raise ValidationError(f"Job with ID '{job_id}' already exists.")

        job = Job(
            id=job_id,
            name=name,
            workload_type=WorkloadType.from_value(workload_type) if isinstance(workload_type, str) else workload_type,
            status=JobStatus.PENDING,
            priority=JobPriority.from_value(priority) if not isinstance(priority, JobPriority) else priority,
            cpu_required=cpu_required,
            memory_required_gb=memory_required_gb,
            gpu_required=gpu_required,
            estimated_runtime_minutes=estimated_runtime_minutes,
            deadline=deadline,
        )
        self._jobs[job.id] = job
        return job

    def submit_job(self, job_or_id: Union[str, Job]) -> Job:
        """Submit a job to the scheduling queue."""
        if isinstance(job_or_id, Job):
            if job_or_id.id not in self._jobs:
                self._jobs[job_or_id.id] = job_or_id
            job = self._jobs[job_or_id.id]
        else:
            job = self.get_job(job_or_id)

        if job.status == JobStatus.QUEUED:
            raise InvalidStateTransitionError(f"Job {job.id} is already QUEUED.")
        if job.status.is_terminal:
            raise InvalidStateTransitionError(
                f"Cannot submit job {job.id} because it is in terminal state {job.status.value}."
            )
        if job.status == JobStatus.RUNNING:
            raise InvalidStateTransitionError(f"Cannot submit job {job.id} because it is already RUNNING.")

        job.status = JobStatus.QUEUED
        if job.submitted_at is None:
            job.submitted_at = self._current_time

        if job.id not in self._queue:
            self._queue.append(job.id)

        self._emit_event(
            EventType.JOB_SUBMITTED,
            job_id=job.id,
            message=f"Job '{job.name}' submitted to queue.",
        )
        return job


    def start_job(self, job_id: str, resource_id: str) -> Job:
        """Start a job on a compute node, routing to the appropriate adapter."""
        job = self.get_job(job_id)
        node = self.get_node(resource_id)

        if job.status == JobStatus.RUNNING:
            raise InvalidStateTransitionError(f"Job {job.id} is already RUNNING.")
        if job.status.is_terminal:
            raise InvalidStateTransitionError(
                f"Cannot start job {job.id} in terminal state {job.status.value}."
            )
        if job.status == JobStatus.PAUSED:
            raise InvalidStateTransitionError(
                f"Job {job.id} is PAUSED. Use resume_job to resume it."
            )

        adapter = self.get_adapter_for_node(node)

        # 1. Adapter node allocation
        adapter.allocate_node(node=node, job=job)

        # 2. Update job domain state
        job.status = JobStatus.RUNNING
        job.allocated_resource_id = node.id
        if job.started_at is None:
            job.started_at = self._current_time

        if job_id in self._queue:
            self._queue.remove(job_id)

        # 3. Trigger workload execution via adapter
        adapter.execute_workload(job_id=job.id, node_id=node.id, job=job, node=node)

        self._emit_event(
            EventType.JOB_STARTED,
            job_id=job.id,
            resource_id=node.id,
            message=f"Job '{job.name}' started on node '{node.id}' via {adapter.__class__.__name__}",
        )
        return job

    def pause_job(self, job_id: str) -> Job:
        """Pause a running job and release its compute node capacity."""
        job = self.get_job(job_id)
        if job.status != JobStatus.RUNNING:
            raise InvalidStateTransitionError(
                f"Cannot pause job {job.id} with status {job.status.value}. Only RUNNING jobs can be paused."
            )

        node_id = job.allocated_resource_id
        if node_id and node_id in self._nodes:
            node = self.get_node(node_id)
            adapter = self.get_adapter_for_node(node)
            adapter.pause_workload(job_id=job.id, node_id=node.id, job=job, node=node)
            node.release_job()

        job.status = JobStatus.PAUSED
        job.allocated_resource_id = None

        self._emit_event(
            EventType.JOB_PAUSED,
            job_id=job.id,
            resource_id=node_id,
            message=f"Job '{job.name}' paused. Elapsed runtime: {job.elapsed_runtime_minutes:.2f} mins.",
            details={"elapsed_runtime_minutes": job.elapsed_runtime_minutes},
        )
        return job

    def resume_job(self, job_id: str, resource_id: Optional[str] = None) -> Job:
        """Resume a paused job on the specified or available compute node."""
        job = self.get_job(job_id)
        if job.status != JobStatus.PAUSED:
            raise InvalidStateTransitionError(
                f"Cannot resume job {job.id} with status {job.status.value}. Only PAUSED jobs can be resumed."
            )

        target_node: Optional[ComputeResource] = None
        if resource_id is not None:
            target_node = self.get_node(resource_id)
            if not target_node.can_accommodate(
                job.cpu_required, job.memory_required_gb, job.gpu_required
            ):
                raise ResourceCapacityError(
                    f"Specified resource {resource_id} cannot accommodate job {job.id}."
                )
        else:
            for node in self._nodes.values():
                if node.can_accommodate(job.cpu_required, job.memory_required_gb, job.gpu_required):
                    target_node = node
                    break
            if target_node is None:
                raise ResourceUnavailableError(
                    f"No available resource in cluster can accommodate paused job {job.id}."
                )

        adapter = self.get_adapter_for_node(target_node)
        adapter.allocate_node(node=target_node, job=job)
        adapter.resume_workload(job_id=job.id, node_id=target_node.id, job=job, node=target_node)

        job.status = JobStatus.RUNNING
        job.allocated_resource_id = target_node.id

        if job.id in self._queue:
            self._queue.remove(job.id)

        self._emit_event(
            EventType.JOB_RESUMED,
            job_id=job.id,
            resource_id=target_node.id,
            message=f"Job '{job.name}' resumed on node '{target_node.id}' via {adapter.__class__.__name__}",
        )
        return job

    def change_job_priority(self, job_id: str, priority: Union[JobPriority, int, str]) -> Job:
        """Update job priority."""
        job = self.get_job(job_id)
        old_priority = job.priority
        new_priority = JobPriority.from_value(priority) if not isinstance(priority, JobPriority) else priority
        job.priority = new_priority

        self._emit_event(
            EventType.JOB_PRIORITY_CHANGED,
            job_id=job.id,
            resource_id=job.allocated_resource_id,
            message=f"Job '{job.name}' priority changed from {old_priority.name} to {new_priority.name}",
        )
        return job

    def cancel_job(self, job_id: str, reason: str = "Job cancelled") -> Job:
        """Cancel an active job and release any occupied node."""
        job = self.get_job(job_id)
        if job.status.is_terminal:
            raise InvalidStateTransitionError(
                f"Cannot cancel job {job.id} because it is already in terminal state {job.status.value}."
            )

        res_id = job.allocated_resource_id
        if res_id and res_id in self._nodes:
            node = self.get_node(res_id)
            adapter = self.get_adapter_for_node(node)
            adapter.cancel_workload(job_id=job.id, node_id=node.id, reason=reason, job=job, node=node)
            node.release_job()

        job.status = JobStatus.CANCELLED
        job.failure_reason = reason
        job.completed_at = self._current_time
        job.allocated_resource_id = None
        if job_id in self._queue:
            self._queue.remove(job_id)

        rec = JobExecutionRecord.from_job(
            job=job,
            completed_at=self._current_time,
            resource_id=res_id,
        )
        self._history.add_record(rec)

        self._emit_event(
            EventType.JOB_CANCELLED,
            job_id=job.id,
            resource_id=res_id,
            message=f"Job '{job.name}' cancelled: {reason}",
        )
        return job

    def complete_job(self, job_id: str) -> Job:
        """Mark a job completed and release its node."""
        job = self.get_job(job_id)
        if job.status.is_terminal:
            raise InvalidStateTransitionError(
                f"Cannot complete job {job.id} because it is already in terminal state {job.status.value}."
            )

        res_id = job.allocated_resource_id
        if res_id and res_id in self._nodes:
            node = self.get_node(res_id)
            adapter = self.get_adapter_for_node(node)
            adapter.release_node(node_id=node.id, job_id=job.id, node=node)
            node.release_job()

        job.status = JobStatus.COMPLETED
        job.completed_at = self._current_time
        job.allocated_resource_id = None
        if job_id in self._queue:
            self._queue.remove(job_id)

        rec = JobExecutionRecord.from_job(
            job=job,
            completed_at=self._current_time,
            resource_id=res_id,
        )
        self._history.add_record(rec)

        self._emit_event(
            EventType.JOB_COMPLETED,
            job_id=job.id,
            resource_id=res_id,
            message=f"Job '{job.name}' completed successfully in {job.elapsed_runtime_minutes:.2f} mins.",
        )
        return job

    def fail_job(self, job_id: str, failure_reason: str = "Workload failure") -> Job:
        """Mark a job failed and release its node."""
        job = self.get_job(job_id)
        if job.status.is_terminal:
            raise InvalidStateTransitionError(
                f"Cannot fail job {job.id} because it is already in terminal state {job.status.value}."
            )

        res_id = job.allocated_resource_id
        if res_id and res_id in self._nodes:
            node = self.get_node(res_id)
            adapter = self.get_adapter_for_node(node)
            adapter.release_node(node_id=node.id, job_id=job.id, node=node)
            node.release_job()

        job.status = JobStatus.FAILED
        job.failure_reason = failure_reason
        job.completed_at = self._current_time
        job.allocated_resource_id = None
        if job_id in self._queue:
            self._queue.remove(job_id)

        rec = JobExecutionRecord.from_job(
            job=job,
            completed_at=self._current_time,
            resource_id=res_id,
        )
        self._history.add_record(rec)

        self._emit_event(
            EventType.JOB_FAILED,
            job_id=job.id,
            resource_id=res_id,
            message=f"Job '{job.name}' failed: {failure_reason}",
        )
        return job

    def get_workload_history(self) -> WorkloadHistory:
        """Return execution history records."""
        return self._history


    # -------------------------------------------------------------------------
    # Event System
    # -------------------------------------------------------------------------

    def subscribe(self, listener: Callable[[Event], None]) -> None:
        """Subscribe a callback to cluster events."""
        self._event_subscribers.append(listener)

    def _emit_event(
        self,
        event_type: EventType,
        job_id: Optional[str] = None,
        resource_id: Optional[str] = None,
        message: str = "",
        details: Optional[Dict[str, Any]] = None,
    ) -> Event:
        """Emit and dispatch event."""
        event = Event(
            id=f"evt-{uuid.uuid4().hex[:8]}",
            event_type=event_type,
            timestamp=self._current_time,
            job_id=job_id,
            resource_id=resource_id,
            message=message,
            details=details or {},
        )
        self._events.append(event)
        for sub in self._event_subscribers:
            sub(event)
        return event

    def get_events(self, event_type: Optional[EventType] = None) -> List[Event]:
        """Return recorded events."""
        if event_type is None:
            return list(self._events)
        return [e for e in self._events if e.event_type == event_type]
