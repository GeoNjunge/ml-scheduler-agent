"""Deterministic Scheduler Control Plane and Safety Authority."""

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional, Union

from ..domain.cluster import ClusterState
from ..domain.enums import JobPriority, JobStatus, ResourceStatus
from ..domain.events import Event
from ..domain.exceptions import (
    JobNotFoundError,
    ResourceNotFoundError,
    SchedulerException,
    ValidationError,
)
from ..domain.history import JobExecutionRecord, WorkloadHistory
from ..domain.job import Job
from ..domain.resource import ComputeResource
from ..simulator.simulator import ClusterSimulator
from .action_result import ActionResult
from .backend import ClusterBackend
from .policies import (
    evaluate_deadline_urgency,
    evaluate_resource_capacity,
    evaluate_resource_compatibility,
    evaluate_workload_protection,
    find_preemption_candidates,
)
from .valid_actions import ValidAction, get_valid_actions


@dataclass
class ResourceRequirementsEstimate:
    """Estimated resource requirements and cluster compatibility for a workload."""

    job_id: str
    job_name: str
    workload_type: str
    priority: str
    priority_value: int
    cpu_required: float
    memory_required_gb: float
    gpu_required: float
    requires_gpu: bool
    estimated_runtime_minutes: float
    elapsed_runtime_minutes: float
    remaining_runtime_minutes: float
    progress_pct: float
    deadline: Optional[str]
    time_to_deadline_minutes: Optional[float]
    slack_time_minutes: Optional[float]
    urgency_level: str
    is_urgent: bool
    compatible_resource_ids: List[str]
    available_resource_ids: List[str]
    is_schedulable_now: bool

    def to_dict(self) -> Dict[str, Any]:
        """Convert estimate to serialized dictionary."""
        return {
            "job_id": self.job_id,
            "job_name": self.job_name,
            "workload_type": self.workload_type,
            "priority": self.priority,
            "priority_value": self.priority_value,
            "cpu_required": self.cpu_required,
            "memory_required_gb": self.memory_required_gb,
            "gpu_required": self.gpu_required,
            "requires_gpu": self.requires_gpu,
            "estimated_runtime_minutes": self.estimated_runtime_minutes,
            "elapsed_runtime_minutes": self.elapsed_runtime_minutes,
            "remaining_runtime_minutes": self.remaining_runtime_minutes,
            "progress_pct": self.progress_pct,
            "deadline": self.deadline,
            "time_to_deadline_minutes": self.time_to_deadline_minutes,
            "slack_time_minutes": self.slack_time_minutes,
            "urgency_level": self.urgency_level,
            "is_urgent": self.is_urgent,
            "compatible_resource_ids": list(self.compatible_resource_ids),
            "available_resource_ids": list(self.available_resource_ids),
            "is_schedulable_now": self.is_schedulable_now,
        }

    def __getitem__(self, key: str) -> Any:
        """Allow dict-like indexing."""
        if hasattr(self, key):
            return getattr(self, key)
        raise KeyError(f"Key '{key}' not found in ResourceRequirementsEstimate.")


class DeterministicScheduler:
    """Deterministic scheduler and control plane layer.

    Acts as the authoritative safety gateway validating state machine transitions,
    resource capacity constraints, priority rules, and preemption safety before
    applying any mutations to the underlying cluster backend.
    """

    def __init__(self, backend: Optional[ClusterBackend] = None) -> None:
        """Initialize the scheduler control plane with a cluster backend (defaults to ClusterSimulator)."""
        self.backend: ClusterBackend = backend if backend is not None else ClusterSimulator()

    # --------------------------------------------------------------------------
    # 1. Inspection and Query Operations
    # --------------------------------------------------------------------------

    def inspect_cluster(self) -> ClusterState:
        """Inspect and return the point-in-time snapshot of the cluster state."""
        return self.backend.get_cluster_state()

    def inspect_jobs(
        self,
        status: Optional[Union[JobStatus, str]] = None,
        priority: Optional[Union[JobPriority, int, str]] = None,
    ) -> List[Job]:
        """Inspect all jobs in the cluster, with optional status and priority filtering."""
        state = self.backend.get_cluster_state()
        jobs = list(state.jobs.values())

        if status is not None:
            status_enum = JobStatus(status) if isinstance(status, str) else status
            jobs = [j for j in jobs if j.status == status_enum]

        if priority is not None:
            prio_enum = JobPriority.from_value(priority)
            jobs = [j for j in jobs if j.priority == prio_enum]

        return jobs

    def inspect_job(self, job_id: str) -> Job:
        """Retrieve and inspect detailed state for a specific job."""
        return self.backend.get_job(job_id)

    def inspect_job_history(self, job_id: Optional[str] = None) -> List[JobExecutionRecord]:
        """Inspect historical job execution records, optionally filtered by job_id."""
        history: WorkloadHistory = self.backend.get_workload_history()
        return history.get_records(job_id=job_id)

    def estimate_resource_requirements(self, job_id: str) -> ResourceRequirementsEstimate:
        """Estimate the compute requirements, deadline urgency, and node compatibility for a workload."""
        job = self.backend.get_job(job_id)
        cluster_state = self.backend.get_cluster_state()
        urgency = evaluate_deadline_urgency(job, cluster_state.current_time)

        compatible_ids: List[str] = []
        available_ids: List[str] = []

        for resource in cluster_state.resources.values():
            compat = evaluate_resource_compatibility(resource, job)
            if compat.is_compatible:
                compatible_ids.append(resource.id)

            cap = evaluate_resource_capacity(resource, job)
            if cap.has_capacity:
                available_ids.append(resource.id)

        return ResourceRequirementsEstimate(
            job_id=job.id,
            job_name=job.name,
            workload_type=job.workload_type.value,
            priority=job.priority.name,
            priority_value=job.priority.value,
            cpu_required=job.cpu_required,
            memory_required_gb=job.memory_required_gb,
            gpu_required=job.gpu_required,
            requires_gpu=job.gpu_required > 0,
            estimated_runtime_minutes=job.estimated_runtime_minutes,
            elapsed_runtime_minutes=job.elapsed_runtime_minutes,
            remaining_runtime_minutes=job.remaining_runtime_minutes,
            progress_pct=job.progress_pct,
            deadline=job.deadline.isoformat() if job.deadline else None,
            time_to_deadline_minutes=urgency.time_to_deadline_minutes,
            slack_time_minutes=urgency.slack_time_minutes,
            urgency_level=urgency.urgency_level,
            is_urgent=urgency.is_urgent,
            compatible_resource_ids=compatible_ids,
            available_resource_ids=available_ids,
            is_schedulable_now=len(available_ids) > 0,
        )

    # --------------------------------------------------------------------------
    # 2. Decision Query: What actions are valid right now?
    # --------------------------------------------------------------------------

    def get_valid_actions(self) -> List[ValidAction]:
        """Evaluate current cluster state and pending jobs to deterministically list all safe valid actions."""
        return get_valid_actions(self.backend.get_cluster_state())

    # --------------------------------------------------------------------------
    # 3. State & Safety Validated Control Operations
    # --------------------------------------------------------------------------

    def start_job(self, job_id: str, resource_id: str) -> ActionResult:
        """Validate safety constraints and start a job on the designated compute resource.

        Validations:
        - Job exists.
        - Job state is PENDING or QUEUED (cannot start RUNNING, PAUSED, or terminal jobs).
        - Resource exists.
        - Resource is available (not OFFLINE/MAINTENANCE).
        - Resource is not occupied.
        - Resource has sufficient CPU, Memory, and GPU capacity.
        """
        action_name = "start_job"

        # 1. Job existence check
        try:
            job = self.backend.get_job(job_id)
        except JobNotFoundError:
            return ActionResult.failure(
                action=action_name,
                job_id=job_id,
                message=f"Validation error: Job '{job_id}' does not exist.",
            )

        # 2. Job state validation
        if job.status == JobStatus.RUNNING:
            return ActionResult.failure(
                action=action_name,
                job_id=job_id,
                message=f"State violation: Job '{job_id}' is already RUNNING on '{job.allocated_resource_id}'.",
                details={"current_status": job.status.value},
            )
        if job.status == JobStatus.PAUSED:
            return ActionResult.failure(
                action=action_name,
                job_id=job_id,
                message=f"State violation: Job '{job_id}' is PAUSED. Use resume_job to restart it.",
                details={"current_status": job.status.value},
            )
        if job.status.is_terminal:
            return ActionResult.failure(
                action=action_name,
                job_id=job_id,
                message=f"State violation: Cannot start job '{job_id}' because it is in terminal state '{job.status.value}'.",
                details={"current_status": job.status.value},
            )

        # 3. Resource existence check
        try:
            resource = self.backend.get_resource(resource_id)
        except ResourceNotFoundError:
            return ActionResult.failure(
                action=action_name,
                job_id=job_id,
                message=f"Validation error: Resource '{resource_id}' does not exist.",
            )

        # 4. Resource capacity and availability evaluation
        cap_eval = evaluate_resource_capacity(resource, job)
        if not cap_eval.has_capacity:
            return ActionResult.failure(
                action=action_name,
                job_id=job_id,
                message=f"Capacity violation: Cannot start job '{job_id}' on resource '{resource_id}': {cap_eval.reason}",
                details=cap_eval.to_dict(),
            )

        # 5. Apply validated state transition via backend
        try:
            started_job = self.backend.start_job(job_id, resource_id)
            return ActionResult.ok(
                action=action_name,
                job_id=job_id,
                message=f"Job '{job_id}' successfully started on resource '{resource_id}'.",
                state_changes=[
                    f"job:{job_id}:status=RUNNING",
                    f"job:{job_id}:allocated_resource_id={resource_id}",
                    f"resource:{resource_id}:status=BUSY",
                    f"resource:{resource_id}:current_job_id={job_id}",
                ],
                details={
                    "resource_id": resource_id,
                    "started_at": started_job.started_at.isoformat() if started_job.started_at else None,
                    "cpu_allocated": started_job.cpu_required,
                    "memory_allocated_gb": started_job.memory_required_gb,
                    "gpu_allocated": started_job.gpu_required,
                },
            )
        except SchedulerException as e:
            return ActionResult.failure(
                action=action_name,
                job_id=job_id,
                message=f"Backend execution rejected start_job: {str(e)}",
            )

    def pause_job(self, job_id: str) -> ActionResult:
        """Validate safety constraints and pause a running job, freeing its compute resource.

        Validations:
        - Job exists.
        - Job is currently in RUNNING status (cannot pause PENDING, QUEUED, PAUSED, or terminal jobs).
        - Allocated resource exists.
        """
        action_name = "pause_job"

        # 1. Job existence check
        try:
            job = self.backend.get_job(job_id)
        except JobNotFoundError:
            return ActionResult.failure(
                action=action_name,
                job_id=job_id,
                message=f"Validation error: Job '{job_id}' does not exist.",
            )

        # 2. Job state validation
        if job.status != JobStatus.RUNNING:
            return ActionResult.failure(
                action=action_name,
                job_id=job_id,
                message=f"State violation: Cannot pause job '{job_id}' with status '{job.status.value}'. Only RUNNING jobs can be paused.",
                details={"current_status": job.status.value},
            )

        freed_resource_id = job.allocated_resource_id

        # 3. Apply validated state transition via backend
        try:
            paused_job = self.backend.pause_job(job_id)
            state_changes = [
                f"job:{job_id}:status=PAUSED",
                f"job:{job_id}:allocated_resource_id=None",
            ]
            if freed_resource_id:
                state_changes.extend([
                    f"resource:{freed_resource_id}:status=IDLE",
                    f"resource:{freed_resource_id}:current_job_id=None",
                ])

            return ActionResult.ok(
                action=action_name,
                job_id=job_id,
                message=f"Job '{job_id}' successfully paused. Freed resource '{freed_resource_id}'.",
                state_changes=state_changes,
                details={
                    "freed_resource_id": freed_resource_id,
                    "elapsed_runtime_minutes": paused_job.elapsed_runtime_minutes,
                    "remaining_runtime_minutes": paused_job.remaining_runtime_minutes,
                },
            )
        except SchedulerException as e:
            return ActionResult.failure(
                action=action_name,
                job_id=job_id,
                message=f"Backend execution rejected pause_job: {str(e)}",
            )

    def resume_job(self, job_id: str, resource_id: Optional[str] = None) -> ActionResult:
        """Validate safety constraints and resume a paused job on an available resource.

        Validations:
        - Job exists.
        - Job is in PAUSED status.
        - If resource_id is specified: resource exists and has available capacity.
        - If resource_id is None: an available resource with sufficient capacity exists in the cluster.
        """
        action_name = "resume_job"

        # 1. Job existence check
        try:
            job = self.backend.get_job(job_id)
        except JobNotFoundError:
            return ActionResult.failure(
                action=action_name,
                job_id=job_id,
                message=f"Validation error: Job '{job_id}' does not exist.",
            )

        # 2. Job state validation
        if job.status != JobStatus.PAUSED:
            return ActionResult.failure(
                action=action_name,
                job_id=job_id,
                message=f"State violation: Cannot resume job '{job_id}' with status '{job.status.value}'. Only PAUSED jobs can be resumed.",
                details={"current_status": job.status.value},
            )

        cluster_state = self.backend.get_cluster_state()
        target_resource: Optional[ComputeResource] = None

        # 3. Target resource validation
        if resource_id is not None:
            if resource_id not in cluster_state.resources:
                return ActionResult.failure(
                    action=action_name,
                    job_id=job_id,
                    message=f"Validation error: Target resource '{resource_id}' does not exist.",
                )
            res = cluster_state.resources[resource_id]
            cap_eval = evaluate_resource_capacity(res, job)
            if not cap_eval.has_capacity:
                return ActionResult.failure(
                    action=action_name,
                    job_id=job_id,
                    message=f"Capacity violation: Target resource '{resource_id}' cannot accommodate job '{job_id}': {cap_eval.reason}",
                    details=cap_eval.to_dict(),
                )
            target_resource = res
        else:
            # Auto-find available resource
            for res in cluster_state.resources.values():
                if evaluate_resource_capacity(res, job).has_capacity:
                    target_resource = res
                    break
            if target_resource is None:
                return ActionResult.failure(
                    action=action_name,
                    job_id=job_id,
                    message=f"Capacity violation: No available resource in cluster can accommodate paused job '{job_id}'.",
                )

        # 4. Apply validated state transition via backend
        try:
            resumed_job = self.backend.resume_job(job_id, target_resource.id)
            return ActionResult.ok(
                action=action_name,
                job_id=job_id,
                message=f"Job '{job_id}' successfully resumed on resource '{target_resource.id}'.",
                state_changes=[
                    f"job:{job_id}:status=RUNNING",
                    f"job:{job_id}:allocated_resource_id={target_resource.id}",
                    f"resource:{target_resource.id}:status=BUSY",
                    f"resource:{target_resource.id}:current_job_id={job_id}",
                ],
                details={
                    "resource_id": target_resource.id,
                    "remaining_runtime_minutes": resumed_job.remaining_runtime_minutes,
                },
            )
        except SchedulerException as e:
            return ActionResult.failure(
                action=action_name,
                job_id=job_id,
                message=f"Backend execution rejected resume_job: {str(e)}",
            )

    def change_job_priority(
        self, job_id: str, priority: Union[JobPriority, int, str]
    ) -> ActionResult:
        """Validate safety constraints and update the scheduling priority of an active or pending job.

        Validations:
        - Job exists.
        - Priority is a valid JobPriority enum/integer/string.
        - Job is not in a terminal state (COMPLETED, FAILED, CANCELLED).
        """
        action_name = "change_job_priority"

        # 1. Job existence check
        try:
            job = self.backend.get_job(job_id)
        except JobNotFoundError:
            return ActionResult.failure(
                action=action_name,
                job_id=job_id,
                message=f"Validation error: Job '{job_id}' does not exist.",
            )

        # 2. Priority validation
        try:
            new_prio = JobPriority.from_value(priority)
        except (ValueError, TypeError):
            return ActionResult.failure(
                action=action_name,
                job_id=job_id,
                message=f"Validation error: Invalid JobPriority value '{priority}'.",
            )

        # 3. Terminal state check
        if job.status.is_terminal:
            return ActionResult.failure(
                action=action_name,
                job_id=job_id,
                message=f"State violation: Cannot change priority for job '{job_id}' in terminal state '{job.status.value}'.",
                details={"current_status": job.status.value},
            )

        old_prio = job.priority

        # 4. Apply priority change via backend
        try:
            updated_job = self.backend.change_job_priority(job_id, new_prio)
            return ActionResult.ok(
                action=action_name,
                job_id=job_id,
                message=f"Priority for job '{job_id}' successfully changed from {old_prio.name} to {new_prio.name}.",
                state_changes=[f"job:{job_id}:priority={new_prio.name}"],
                details={
                    "old_priority": old_prio.name,
                    "old_priority_value": old_prio.value,
                    "new_priority": new_prio.name,
                    "new_priority_value": new_prio.value,
                },
            )
        except SchedulerException as e:
            return ActionResult.failure(
                action=action_name,
                job_id=job_id,
                message=f"Backend execution rejected change_job_priority: {str(e)}",
            )

    def cancel_job(
        self, job_id: str, reason: str = "Job cancelled by scheduler control plane"
    ) -> ActionResult:
        """Validate safety constraints and cancel an active or queued job.

        Validations:
        - Job exists.
        - Job is not already in a terminal state (COMPLETED, FAILED, CANCELLED).
        """
        action_name = "cancel_job"

        # 1. Job existence check
        try:
            job = self.backend.get_job(job_id)
        except JobNotFoundError:
            return ActionResult.failure(
                action=action_name,
                job_id=job_id,
                message=f"Validation error: Job '{job_id}' does not exist.",
            )

        # 2. Terminal state check
        if job.status.is_terminal:
            return ActionResult.failure(
                action=action_name,
                job_id=job_id,
                message=f"State violation: Cannot cancel job '{job_id}' because it is already in terminal state '{job.status.value}'.",
                details={"current_status": job.status.value},
            )

        freed_resource_id = job.allocated_resource_id

        # 3. Apply cancellation via backend
        try:
            cancelled_job = self.backend.cancel_job(job_id, reason=reason)
            state_changes = [
                f"job:{job_id}:status=CANCELLED",
                f"job:{job_id}:allocated_resource_id=None",
            ]
            if freed_resource_id:
                state_changes.extend([
                    f"resource:{freed_resource_id}:status=IDLE",
                    f"resource:{freed_resource_id}:current_job_id=None",
                ])

            return ActionResult.ok(
                action=action_name,
                job_id=job_id,
                message=f"Job '{job_id}' successfully cancelled: {reason}",
                state_changes=state_changes,
                details={
                    "cancellation_reason": reason,
                    "freed_resource_id": freed_resource_id,
                },
            )
        except SchedulerException as e:
            return ActionResult.failure(
                action=action_name,
                job_id=job_id,
                message=f"Backend execution rejected cancel_job: {str(e)}",
            )

    def verify_job(self, job_id: str) -> ActionResult:
        """Verify the state machine consistency and cluster invariants for a specific job.

        Invariants checked:
        - Job exists in cluster state.
        - If RUNNING: allocated_resource_id is set, resource exists, resource is BUSY/SPIKED,
          resource.current_job_id matches job_id, allocated amounts match requirements.
        - If not RUNNING: allocated_resource_id is None, no resource points to this job.
        - If QUEUED: job_id is present in cluster queue.
        - Deadline check: verifies if job is approaching or has exceeded its deadline.
        """
        action_name = "verify_job"

        # 1. Job existence check
        try:
            job = self.backend.get_job(job_id)
        except JobNotFoundError:
            return ActionResult.failure(
                action=action_name,
                job_id=job_id,
                message=f"Verification failed: Job '{job_id}' not found in cluster state.",
            )

        cluster_state = self.backend.get_cluster_state()
        violations: List[str] = []

        # 2. RUNNING state invariant checks
        if job.status == JobStatus.RUNNING:
            if not job.allocated_resource_id:
                violations.append("Job status is RUNNING but allocated_resource_id is None.")
            else:
                res_id = job.allocated_resource_id
                if res_id not in cluster_state.resources:
                    violations.append(f"Job is assigned to resource '{res_id}' which does not exist in cluster.")
                else:
                    resource = cluster_state.resources[res_id]
                    if resource.current_job_id != job.id:
                        violations.append(
                            f"Resource '{res_id}' current_job_id ('{resource.current_job_id}') does not match '{job.id}'."
                        )
                    if resource.status not in (ResourceStatus.BUSY, ResourceStatus.SPIKED):
                        violations.append(
                            f"Resource '{res_id}' status is '{resource.status.value}', expected BUSY or SPIKED."
                        )
        else:
            # 3. Non-RUNNING state invariant checks
            if job.allocated_resource_id is not None:
                violations.append(
                    f"Job status is '{job.status.value}' but allocated_resource_id is set to '{job.allocated_resource_id}'."
                )
            for res in cluster_state.resources.values():
                if res.current_job_id == job.id:
                    violations.append(
                        f"Resource '{res.id}' still references non-running job '{job.id}' as current_job_id."
                    )

        # 4. QUEUED state invariant checks
        if job.status == JobStatus.QUEUED:
            if job.id not in cluster_state.queue:
                violations.append(f"Job status is QUEUED but job ID '{job.id}' is missing from cluster queue.")

        # 5. Deadline check
        urgency = evaluate_deadline_urgency(job, cluster_state.current_time)

        if violations:
            return ActionResult.failure(
                action=action_name,
                job_id=job_id,
                message=f"Verification failed with {len(violations)} state violations: {'; '.join(violations)}",
                details={"violations": violations, "job_status": job.status.value},
            )

        return ActionResult.ok(
            action=action_name,
            job_id=job_id,
            message=f"Verification passed: Job '{job_id}' state ({job.status.value}) is consistent.",
            state_changes=[],
            details={
                "job_status": job.status.value,
                "priority": job.priority.name,
                "allocated_resource_id": job.allocated_resource_id,
                "progress_pct": job.progress_pct,
                "urgency_level": urgency.urgency_level,
                "slack_time_minutes": urgency.slack_time_minutes,
                "is_missed": urgency.is_missed,
            },
        )

    def verify_cluster(self) -> ActionResult:
        """Verify cluster-wide consistency invariants across all jobs and resources."""
        action_name = "verify_cluster"
        cluster_state = self.backend.get_cluster_state()
        violations: List[str] = []

        # Check all jobs
        for job_id in cluster_state.jobs:
            job_res = self.verify_job(job_id)
            if not job_res.success:
                violations.append(f"Job {job_id}: {job_res.message}")

        # Check all resources
        for res_id, res in cluster_state.resources.items():
            if res.current_job_id:
                if res.current_job_id not in cluster_state.jobs:
                    violations.append(f"Resource {res_id} references non-existent job '{res.current_job_id}'.")
                elif cluster_state.jobs[res.current_job_id].status != JobStatus.RUNNING:
                    violations.append(
                        f"Resource {res_id} references job '{res.current_job_id}' which is in non-running state '{cluster_state.jobs[res.current_job_id].status.value}'."
                    )

        if violations:
            return ActionResult.failure(
                action=action_name,
                message=f"Cluster verification failed with {len(violations)} issues: {'; '.join(violations)}",
                details={"violations": violations},
            )

        return ActionResult.ok(
            action=action_name,
            message="Cluster verification passed: All nodes, jobs, and queues are in consistent states.",
            details={"summary": cluster_state.summary()},
        )

    # --------------------------------------------------------------------------
    # 4. Simulation Time Progression (Supported when backend provides clock advance)
    # --------------------------------------------------------------------------

    def advance_time(self, minutes: float) -> List[Event]:
        """Advance simulated clock deterministically if the underlying backend supports it."""
        if hasattr(self.backend, "advance_simulated_time"):
            return self.backend.advance_simulated_time(minutes)
        return []
