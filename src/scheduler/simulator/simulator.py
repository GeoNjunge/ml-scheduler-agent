from __future__ import annotations

"""Deterministic ML Workload and Compute Cluster Simulator."""

from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional, Sequence, Union
import uuid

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


class ClusterSimulator:
    """Deterministic local simulator for ML workloads, compute nodes, and scheduling lifecycles."""

    def __init__(self, start_time: Optional[datetime] = None) -> None:
        """Initialize simulator with a deterministic initial clock."""
        self.current_time: datetime = (
            start_time if start_time is not None else datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
        )
        self.resources: Dict[str, ComputeResource] = {}
        self.jobs: Dict[str, Job] = {}
        self.queue: List[str] = []
        self.events: List[Event] = []
        self.history: WorkloadHistory = WorkloadHistory()
        self._event_subscribers: List[Callable[[Event], None]] = []
        self._deadline_warned_jobs: set[str] = set()

    # --------------------------------------------------------------------------
    # Event Handling
    # --------------------------------------------------------------------------

    def subscribe(self, listener: Callable[[Event], None]) -> None:
        """Subscribe a callback to all emitted events."""
        self._event_subscribers.append(listener)

    def _emit_event(
        self,
        event_type: EventType,
        job_id: Optional[str] = None,
        resource_id: Optional[str] = None,
        message: str = "",
        details: Optional[Dict[str, Any]] = None,
    ) -> Event:
        """Emit, store, and dispatch an event."""
        event = Event(
            id=f"evt-{uuid.uuid4().hex[:8]}",
            event_type=event_type,
            timestamp=self.current_time,
            job_id=job_id,
            resource_id=resource_id,
            message=message,
            details=details or {},
        )
        self.events.append(event)
        for sub in self._event_subscribers:
            sub(event)
        return event

    def get_events(self, event_type: Optional[EventType] = None) -> List[Event]:
        """Return recorded events, optionally filtered by event type."""
        if event_type is None:
            return list(self.events)
        return [e for e in self.events if e.event_type == event_type]

    def get_workload_history(self) -> WorkloadHistory:
        """Return the completed/failed workload history records."""
        return self.history

    # --------------------------------------------------------------------------
    # Resource & Dynamic Compute Management
    # --------------------------------------------------------------------------

    def register_node(
        self,
        node_or_spec: Union[ComputeResource, Dict[str, Any]],
    ) -> ComputeResource:
        """Dynamically register a compute node or spec in the simulator."""
        if isinstance(node_or_spec, ComputeResource):
            resource = node_or_spec
        elif isinstance(node_or_spec, dict):
            resource = ComputeResource.from_dict(node_or_spec)
        else:
            resource = node_or_spec.to_compute_resource()

        if resource.id in self.resources:
            self.resources[resource.id] = resource
            return resource

        return self.add_resource(resource)

    def list_nodes(self) -> List[ComputeResource]:
        """List all registered compute nodes."""
        return list(self.resources.values())

    def get_node(self, node_id: str) -> ComputeResource:
        """Retrieve a compute node by ID."""
        return self.get_resource(node_id)

    def set_execution_mode(
        self,
        mode: Union[ExecutionMode, str],
        node_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Toggle execution mode globally or per-node in the simulator."""
        from ..domain.enums import ExecutionMode, ProviderType
        parsed_mode = ExecutionMode.from_value(mode)

        if node_id:
            node = self.get_resource(node_id)
            node.execution_mode = parsed_mode
            node.provider_type = ProviderType.GCP if parsed_mode == ExecutionMode.REAL_GCP else ProviderType.SIMULATED
            return {
                "scope": "node",
                "node_id": node_id,
                "execution_mode": parsed_mode.value,
                "provider_type": node.provider_type.value,
            }

        for node in self.resources.values():
            node.execution_mode = parsed_mode
            node.provider_type = ProviderType.GCP if parsed_mode == ExecutionMode.REAL_GCP else ProviderType.SIMULATED

        return {
            "scope": "global",
            "execution_mode": parsed_mode.value,
            "nodes_updated": len(self.resources),
        }

    def get_execution_mode(self, node_id: Optional[str] = None) -> Any:
        """Get execution mode for a node or global default."""
        from ..domain.enums import ExecutionMode
        if node_id and node_id in self.resources:
            return self.resources[node_id].execution_mode
        return ExecutionMode.SIMULATED

    def add_resource(self, resource: ComputeResource) -> ComputeResource:
        """Register a compute resource in the simulator."""
        if resource.id in self.resources:
            raise ValidationError(f"Resource with ID '{resource.id}' already exists.")
        self.resources[resource.id] = resource
        return resource

    def get_resource(self, resource_id: str) -> ComputeResource:
        """Retrieve a resource by ID or raise ResourceNotFoundError."""
        if resource_id not in self.resources:
            raise ResourceNotFoundError(f"Resource '{resource_id}' not found.")
        return self.resources[resource_id]


    # --------------------------------------------------------------------------
    # Job Creation and Submission
    # --------------------------------------------------------------------------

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
        """Create a new job and register it in PENDING status."""
        job_id = id or f"job-{uuid.uuid4().hex[:8]}"
        if job_id in self.jobs:
            raise ValidationError(f"Job with ID '{job_id}' already exists.")

        job = Job(
            id=job_id,
            name=name,
            workload_type=WorkloadType.from_value(workload_type),
            status=JobStatus.PENDING,
            priority=JobPriority.from_value(priority),
            cpu_required=cpu_required,
            memory_required_gb=memory_required_gb,
            gpu_required=gpu_required,
            estimated_runtime_minutes=estimated_runtime_minutes,
            deadline=deadline,
        )
        self.jobs[job.id] = job
        return job

    def create_jobs(self, jobs_data: Sequence[Dict[str, Any]]) -> List[Job]:
        """Bulk create jobs from a list of parameter dictionaries."""
        return [self.create_job(**data) for data in jobs_data]

    def submit_job(self, job_or_id: Union[str, Job]) -> Job:
        """Submit a job to the cluster queue."""
        if isinstance(job_or_id, Job):
            if job_or_id.id not in self.jobs:
                self.jobs[job_or_id.id] = job_or_id
            job = self.jobs[job_or_id.id]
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
            job.submitted_at = self.current_time

        if job.id not in self.queue:
            self.queue.append(job.id)

        self._emit_event(
            event_type=EventType.JOB_SUBMITTED,
            job_id=job.id,
            message=f"Job '{job.name}' ({job.id}) submitted to queue with priority {job.priority.name}.",
            details={"priority": job.priority.value, "workload_type": job.workload_type.value},
        )
        return job

    def submit_jobs(self, jobs_or_ids: Sequence[Union[str, Job]]) -> List[Job]:
        """Bulk submit jobs to the queue."""
        return [self.submit_job(j) for j in jobs_or_ids]

    def get_job(self, job_id: str) -> Job:
        """Retrieve a job by ID or raise JobNotFoundError."""
        if job_id not in self.jobs:
            raise JobNotFoundError(f"Job '{job_id}' not found.")
        return self.jobs[job_id]

    # --------------------------------------------------------------------------
    # Job Lifecycle Operations
    # --------------------------------------------------------------------------

    def start_job(self, job_id: str, resource_id: str) -> Job:
        """Allocate a job to a specific resource and transition it to RUNNING status."""
        job = self.get_job(job_id)
        resource = self.get_resource(resource_id)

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

        # Allocate on resource (performs capacity and availability validations)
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

        if job.id in self.queue:
            self.queue.remove(job.id)

        self._emit_event(
            event_type=EventType.JOB_STARTED,
            job_id=job.id,
            resource_id=resource.id,
            message=f"Job '{job.name}' ({job.id}) started on resource '{resource.id}'.",
            details={
                "cpu_allocated": job.cpu_required,
                "memory_allocated_gb": job.memory_required_gb,
                "gpu_allocated": job.gpu_required,
            },
        )
        return job

    def start_jobs(self, allocations: Sequence[tuple[str, str]]) -> List[Job]:
        """Bulk start jobs given pairs of (job_id, resource_id)."""
        return [self.start_job(jid, rid) for jid, rid in allocations]

    def pause_job(self, job_id: str) -> Job:
        """Pause a running job, freeing its allocated compute resource."""
        job = self.get_job(job_id)

        if job.status != JobStatus.RUNNING:
            raise InvalidStateTransitionError(
                f"Cannot pause job {job.id} with status {job.status.value}. Only RUNNING jobs can be paused."
            )

        res_id = job.allocated_resource_id
        if res_id and res_id in self.resources:
            self.resources[res_id].release_job()

        job.status = JobStatus.PAUSED
        job.allocated_resource_id = None

        self._emit_event(
            event_type=EventType.JOB_PAUSED,
            job_id=job.id,
            resource_id=res_id,
            message=f"Job '{job.name}' ({job.id}) paused. Elapsed runtime: {job.elapsed_runtime_minutes:.2f} mins.",
            details={"elapsed_runtime_minutes": job.elapsed_runtime_minutes},
        )
        return job

    def pause_jobs(self, job_ids: Sequence[str]) -> List[Job]:
        """Bulk pause jobs."""
        return [self.pause_job(jid) for jid in job_ids]

    def resume_job(self, job_id: str, resource_id: Optional[str] = None) -> Job:
        """Resume a paused job on an available or specified resource."""
        job = self.get_job(job_id)

        if job.status != JobStatus.PAUSED:
            raise InvalidStateTransitionError(
                f"Cannot resume job {job.id} with status {job.status.value}. Only PAUSED jobs can be resumed."
            )

        # Select target resource
        target_resource: Optional[ComputeResource] = None
        if resource_id is not None:
            target_resource = self.get_resource(resource_id)
            if not target_resource.can_accommodate(
                job.cpu_required, job.memory_required_gb, job.gpu_required
            ):
                raise ResourceCapacityError(
                    f"Specified resource {resource_id} cannot accommodate job {job.id}."
                )
        else:
            # Auto-find matching available resource
            for res in self.resources.values():
                if res.can_accommodate(job.cpu_required, job.memory_required_gb, job.gpu_required):
                    target_resource = res
                    break
            if target_resource is None:
                raise ResourceUnavailableError(
                    f"No available resource in cluster can accommodate paused job {job.id}."
                )

        target_resource.allocate_job(
            job_id=job.id,
            cpu_req=job.cpu_required,
            mem_req_gb=job.memory_required_gb,
            gpu_req=job.gpu_required,
        )

        job.status = JobStatus.RUNNING
        job.allocated_resource_id = target_resource.id

        self._emit_event(
            event_type=EventType.JOB_RESUMED,
            job_id=job.id,
            resource_id=target_resource.id,
            message=f"Job '{job.name}' ({job.id}) resumed on resource '{target_resource.id}'.",
            details={"remaining_runtime_minutes": job.remaining_runtime_minutes},
        )
        return job

    def resume_jobs(self, job_allocations: Sequence[Union[str, tuple[str, Optional[str]]]]) -> List[Job]:
        """Bulk resume jobs."""
        results = []
        for item in job_allocations:
            if isinstance(item, tuple):
                jid, rid = item
                results.append(self.resume_job(jid, rid))
            else:
                results.append(self.resume_job(item))
        return results

    def complete_job(self, job_id: str) -> Job:
        """Complete a job, freeing resources and recording historical execution."""
        job = self.get_job(job_id)

        if job.status.is_terminal:
            raise InvalidStateTransitionError(
                f"Cannot complete job {job.id} because it is already in terminal state {job.status.value}."
            )

        res_id = job.allocated_resource_id
        if res_id and res_id in self.resources:
            self.resources[res_id].release_job()

        job.status = JobStatus.COMPLETED
        job.completed_at = self.current_time
        job.allocated_resource_id = None
        if job.id in self.queue:
            self.queue.remove(job.id)

        # Record in history
        history_record = JobExecutionRecord.from_job(
            job=job,
            completed_at=self.current_time,
            resource_id=res_id,
        )
        self.history.add_record(history_record)

        self._emit_event(
            event_type=EventType.JOB_COMPLETED,
            job_id=job.id,
            resource_id=res_id,
            message=f"Job '{job.name}' ({job.id}) completed successfully in {job.elapsed_runtime_minutes:.2f} mins.",
            details={
                "actual_runtime_minutes": job.elapsed_runtime_minutes,
                "estimated_runtime_minutes": job.estimated_runtime_minutes,
            },
        )
        return job

    def complete_jobs(self, job_ids: Sequence[str]) -> List[Job]:
        """Bulk complete jobs."""
        return [self.complete_job(jid) for jid in job_ids]

    def fail_job(self, job_id: str, failure_reason: str = "Workload execution failure") -> Job:
        """Fail a job with a reason, releasing resources and recording to history."""
        job = self.get_job(job_id)

        if job.status.is_terminal:
            raise InvalidStateTransitionError(
                f"Cannot fail job {job.id} because it is already in terminal state {job.status.value}."
            )

        res_id = job.allocated_resource_id
        if res_id and res_id in self.resources:
            self.resources[res_id].release_job()

        job.status = JobStatus.FAILED
        job.failure_reason = failure_reason
        job.completed_at = self.current_time
        job.allocated_resource_id = None
        if job.id in self.queue:
            self.queue.remove(job.id)

        # Record in history
        history_record = JobExecutionRecord.from_job(
            job=job,
            completed_at=self.current_time,
            resource_id=res_id,
        )
        self.history.add_record(history_record)

        self._emit_event(
            event_type=EventType.JOB_FAILED,
            job_id=job.id,
            resource_id=res_id,
            message=f"Job '{job.name}' ({job.id}) failed: {failure_reason}",
            details={"failure_reason": failure_reason},
        )
        return job

    def fail_jobs(self, job_failures: Sequence[tuple[str, str]]) -> List[Job]:
        """Bulk fail jobs."""
        return [self.fail_job(jid, reason) for jid, reason in job_failures]

    def cancel_job(self, job_id: str, reason: str = "Job cancelled by user/scheduler") -> Job:
        """Cancel a job, releasing resources if running, and recording historical execution."""
        job = self.get_job(job_id)

        if job.status.is_terminal:
            raise InvalidStateTransitionError(
                f"Cannot cancel job {job.id} because it is already in terminal state {job.status.value}."
            )

        res_id = job.allocated_resource_id
        if res_id and res_id in self.resources:
            self.resources[res_id].release_job()

        job.status = JobStatus.CANCELLED
        job.failure_reason = reason
        job.completed_at = self.current_time
        job.allocated_resource_id = None
        if job.id in self.queue:
            self.queue.remove(job.id)

        # Record in history
        history_record = JobExecutionRecord.from_job(
            job=job,
            completed_at=self.current_time,
            resource_id=res_id,
        )
        self.history.add_record(history_record)

        self._emit_event(
            event_type=EventType.JOB_CANCELLED,
            job_id=job.id,
            resource_id=res_id,
            message=f"Job '{job.name}' ({job.id}) cancelled: {reason}",
            details={"cancellation_reason": reason},
        )
        return job

    def cancel_jobs(self, job_ids: Sequence[str], reason: str = "Job cancelled") -> List[Job]:
        """Bulk cancel jobs."""
        return [self.cancel_job(jid, reason=reason) for jid in job_ids]

    def change_job_priority(self, job_id: str, priority: Union[JobPriority, int, str]) -> Job:
        """Change priority of an active or pending job."""
        job = self.get_job(job_id)
        if job.status.is_terminal:
            raise InvalidStateTransitionError(
                f"Cannot change priority for job {job.id} in terminal state {job.status.value}."
            )
        old_priority = job.priority
        new_priority = JobPriority.from_value(priority)
        job.priority = new_priority

        self._emit_event(
            event_type=EventType.JOB_PRIORITY_CHANGED,
            job_id=job.id,
            resource_id=job.allocated_resource_id,
            message=f"Job '{job.name}' ({job.id}) priority changed from {old_priority.name} to {new_priority.name}.",
            details={"old_priority": old_priority.value, "new_priority": new_priority.value},
        )
        return job


    # --------------------------------------------------------------------------
    # Telemetry and Resource Utilization
    # --------------------------------------------------------------------------

    def update_resource_utilization(
        self,
        resource_id: str,
        cpu_utilization: Optional[float] = None,
        memory_utilization: Optional[float] = None,
        gpu_utilization: Optional[float] = None,
        status: Optional[ResourceStatus] = None,
        trigger_spike: bool = False,
    ) -> ComputeResource:
        """Update telemetry utilization for a resource, detecting spikes and emitting events."""
        resource = self.get_resource(resource_id)

        target_status = status
        is_spike = trigger_spike

        if cpu_utilization is not None and cpu_utilization >= 95.0:
            is_spike = True
        if memory_utilization is not None and memory_utilization >= 95.0:
            is_spike = True
        if gpu_utilization is not None and gpu_utilization >= 95.0:
            is_spike = True

        if is_spike and target_status is None:
            target_status = ResourceStatus.SPIKED

        resource.update_utilization(
            cpu_utilization=cpu_utilization,
            memory_utilization=memory_utilization,
            gpu_utilization=gpu_utilization,
            status=target_status,
        )

        if is_spike:
            self._emit_event(
                event_type=EventType.RESOURCE_SPIKE,
                resource_id=resource.id,
                job_id=resource.current_job_id,
                message=f"Resource spike detected on '{resource.id}' (CPU: {resource.cpu_utilization}%, RAM: {resource.memory_utilization}%, GPU: {resource.gpu_utilization}%).",
                details={
                    "cpu_utilization": resource.cpu_utilization,
                    "memory_utilization": resource.memory_utilization,
                    "gpu_utilization": resource.gpu_utilization,
                },
            )
        return resource

    # --------------------------------------------------------------------------
    # Simulated Time Advancement
    # --------------------------------------------------------------------------

    def advance_simulated_time(
        self, minutes: float, deadline_warning_threshold_minutes: float = 30.0
    ) -> List[Event]:
        """Advance the simulated clock deterministically, progressing active jobs and checking events."""
        if minutes < 0:
            raise ValidationError(f"Cannot advance time by negative minutes: {minutes}")

        starting_event_count = len(self.events)
        self.current_time += timedelta(minutes=minutes)

        # Progress running jobs
        running_jobs = [j for j in self.jobs.values() if j.status == JobStatus.RUNNING]
        for job in running_jobs:
            job.elapsed_runtime_minutes += minutes
            if job.elapsed_runtime_minutes >= job.estimated_runtime_minutes:
                # Job has completed its required work
                self.complete_job(job.id)

        # Check deadline status for all active jobs
        for job in self.jobs.values():
            if job.deadline is not None and not job.is_terminal:
                if job.id not in self._deadline_warned_jobs and job.is_deadline_approaching(
                    self.current_time, threshold_minutes=deadline_warning_threshold_minutes
                ):
                    self._deadline_warned_jobs.add(job.id)
                    time_remaining_to_deadline = (
                        (job.deadline - self.current_time).total_seconds() / 60.0
                    )
                    self._emit_event(
                        event_type=EventType.DEADLINE_APPROACHING,
                        job_id=job.id,
                        resource_id=job.allocated_resource_id,
                        message=(
                            f"Deadline approaching for job '{job.name}' ({job.id}). "
                            f"Time to deadline: {time_remaining_to_deadline:.1f}m, remaining work: {job.remaining_runtime_minutes:.1f}m."
                        ),
                        details={
                            "time_to_deadline_minutes": round(time_remaining_to_deadline, 2),
                            "remaining_runtime_minutes": job.remaining_runtime_minutes,
                            "deadline": job.deadline.isoformat(),
                            "priority": job.priority.name,
                        },
                    )

        return self.events[starting_event_count:]

    # --------------------------------------------------------------------------
    # Cluster State
    # --------------------------------------------------------------------------

    def return_cluster_state(self) -> ClusterState:
        """Return a snapshot of current resources, jobs, queue, and overall cluster utilization."""
        return ClusterState(
            resources=dict(self.resources),
            jobs=dict(self.jobs),
            queue=list(self.queue),
            current_time=self.current_time,
        )

    def get_cluster_state(self) -> ClusterState:
        """Alias for return_cluster_state."""
        return self.return_cluster_state()
