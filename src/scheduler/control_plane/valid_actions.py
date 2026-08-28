"""Deterministic decision-independent valid actions query functions."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from ..domain.cluster import ClusterState
from ..domain.enums import JobStatus
from ..domain.job import Job
from .policies import (
    evaluate_resource_capacity,
    find_preemption_candidates,
    rank_jobs_by_priority_and_urgency,
)


@dataclass
class ValidAction:
    """Represents a strictly valid, safe scheduling action executable at the current instant."""

    action: str  # "start_job", "pause_job", "resume_job", "cancel_job", "change_job_priority"
    job_id: str
    resource_id: Optional[str] = None
    priority: int = 0  # Action ranking priority score
    reason: str = ""
    parameters: Dict[str, Any] = field(default_factory=dict)
    target_for_job_id: Optional[str] = None  # If this action enables another job (e.g. preemption)

    def to_dict(self) -> Dict[str, Any]:
        """Convert ValidAction to serializable dictionary."""
        return {
            "action": self.action,
            "job_id": self.job_id,
            "resource_id": self.resource_id,
            "priority": self.priority,
            "reason": self.reason,
            "parameters": dict(self.parameters),
            "target_for_job_id": self.target_for_job_id,
        }

    def __getitem__(self, key: str) -> Any:
        """Allow dict-like indexing."""
        if hasattr(self, key):
            return getattr(self, key)
        raise KeyError(f"Key '{key}' not found in ValidAction.")

    def __contains__(self, key: str) -> bool:
        """Allow 'key in action' checks."""
        return key in ("action", "job_id", "resource_id", "priority", "reason", "parameters", "target_for_job_id")


def get_valid_actions(
    cluster_state: ClusterState,
    jobs: Optional[Dict[str, Job]] = None,
) -> List[ValidAction]:
    """Evaluate current cluster state and pending/active jobs to answer:

    'What actions are valid right now?' deterministically without using an LLM.

    Evaluates:
    1. Direct start actions for queued/pending jobs on available nodes.
    2. Safe preemption actions (pausing lower-priority running jobs) to unblock high-priority/urgent jobs.
    3. Resume actions for paused jobs on available nodes.
    4. Safe pause actions for currently running jobs.
    5. Safe cancel actions for non-terminal jobs.

    Returns:
        List of ValidAction instances ranked deterministically by priority and urgency.
    """
    valid_actions: List[ValidAction] = []
    all_jobs = jobs if jobs is not None else cluster_state.jobs
    current_time = cluster_state.current_time

    # Collect job lists by status
    queued_or_pending_jobs = [
        j for j in all_jobs.values() if j.status in (JobStatus.QUEUED, JobStatus.PENDING)
    ]
    running_jobs = [j for j in all_jobs.values() if j.status == JobStatus.RUNNING]
    paused_jobs = [j for j in all_jobs.values() if j.status == JobStatus.PAUSED]

    # Rank queued jobs by priority and urgency
    ranked_queued_jobs = rank_jobs_by_priority_and_urgency(queued_or_pending_jobs, current_time)

    # 1. Evaluate Direct Start Actions for queued/pending jobs
    for job in ranked_queued_jobs:
        can_start_anywhere = False
        for resource in cluster_state.resources.values():
            cap_eval = evaluate_resource_capacity(resource, job)
            if cap_eval.has_capacity:
                can_start_anywhere = True
                valid_actions.append(
                    ValidAction(
                        action="start_job",
                        job_id=job.id,
                        resource_id=resource.id,
                        priority=job.priority.value + 100,  # Direct starts get top priority bonus
                        reason=(
                            f"Resource '{resource.id}' ({resource.resource_type.value}) has capacity "
                            f"(CPU: {resource.available_cpu}, RAM: {resource.available_memory_gb}GB, "
                            f"GPU: {resource.available_gpu}) to start job '{job.id}' ({job.priority.name})."
                        ),
                        parameters={"job_id": job.id, "resource_id": resource.id},
                    )
                )

        # 2. If high-priority/critical job cannot start directly, evaluate Safe Preemption
        if not can_start_anywhere:
            preemption_candidates = find_preemption_candidates(cluster_state, job)
            for cand in preemption_candidates:
                valid_actions.append(
                    ValidAction(
                        action="pause_job",
                        job_id=cand.running_job_id,
                        resource_id=cand.resource_id,
                        priority=cand.target_job_priority.value + 50,  # Preemptions get high priority
                        reason=(
                            f"Preempt lower-priority job '{cand.running_job_id}' ({cand.running_job_priority.name}) "
                            f"on '{cand.resource_id}' to free capacity for {job.priority.name} job '{job.id}'."
                        ),
                        target_for_job_id=job.id,
                        parameters={
                            "job_id": cand.running_job_id,
                            "preempt_for_job_id": job.id,
                            "resource_id": cand.resource_id,
                        },
                    )
                )

    # 3. Evaluate Resume Actions for paused jobs
    for job in paused_jobs:
        for resource in cluster_state.resources.values():
            cap_eval = evaluate_resource_capacity(resource, job)
            if cap_eval.has_capacity:
                valid_actions.append(
                    ValidAction(
                        action="resume_job",
                        job_id=job.id,
                        resource_id=resource.id,
                        priority=job.priority.value + 20,
                        reason=(
                            f"Resource '{resource.id}' is available to resume paused job '{job.id}' "
                            f"({job.remaining_runtime_minutes:.1f}m remaining)."
                        ),
                        parameters={"job_id": job.id, "resource_id": resource.id},
                    )
                )

    # 4. Evaluate Pause Actions for running jobs
    for job in running_jobs:
        # Avoid duplicate pause actions if already added as a preemption action
        already_added = any(
            a.action == "pause_job" and a.job_id == job.id for a in valid_actions
        )
        if not already_added:
            valid_actions.append(
                ValidAction(
                    action="pause_job",
                    job_id=job.id,
                    resource_id=job.allocated_resource_id,
                    priority=0,
                    reason=f"Job '{job.id}' is actively RUNNING on '{job.allocated_resource_id}' and can be paused.",
                    parameters={"job_id": job.id},
                )
            )

    # 5. Evaluate Cancel Actions for non-terminal jobs
    for job in all_jobs.values():
        if not job.is_terminal:
            valid_actions.append(
                ValidAction(
                    action="cancel_job",
                    job_id=job.id,
                    priority=-10,
                    reason=f"Job '{job.id}' is currently in state {job.status.value} and can be cancelled.",
                    parameters={"job_id": job.id},
                )
            )

    # Sort actions deterministically: highest priority score first, then action name, then job_id
    valid_actions.sort(
        key=lambda a: (-a.priority, a.action, a.job_id, a.resource_id or "")
    )

    return valid_actions
