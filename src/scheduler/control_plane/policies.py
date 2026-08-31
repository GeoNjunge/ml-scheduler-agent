"""Deterministic scheduling policies and safety rule evaluations."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from ..domain.cluster import ClusterState
from ..domain.enums import JobPriority, JobStatus, ResourceStatus, ResourceType, WorkloadType
from ..domain.job import Job
from ..domain.resource import ComputeResource


@dataclass
class CapacityEvaluation:
    """Evaluation of whether a compute resource has sufficient capacity for a job."""

    has_capacity: bool
    cpu_available: float
    cpu_required: float
    cpu_sufficient: bool
    memory_available_gb: float
    memory_required_gb: float
    memory_sufficient: bool
    gpu_available: float
    gpu_required: float
    gpu_sufficient: bool
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """Convert evaluation to serializable dictionary."""
        return {
            "has_capacity": self.has_capacity,
            "cpu_available": self.cpu_available,
            "cpu_required": self.cpu_required,
            "cpu_sufficient": self.cpu_sufficient,
            "memory_available_gb": self.memory_available_gb,
            "memory_required_gb": self.memory_required_gb,
            "memory_sufficient": self.memory_sufficient,
            "gpu_available": self.gpu_available,
            "gpu_required": self.gpu_required,
            "gpu_sufficient": self.gpu_sufficient,
            "reason": self.reason,
        }


@dataclass
class CompatibilityEvaluation:
    """Evaluation of whether a compute resource hardware specifications match workload requirements."""

    is_compatible: bool
    hardware_match: bool
    gpu_compatible: bool
    cpu_compatible: bool
    memory_compatible: bool
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """Convert evaluation to serializable dictionary."""
        return {
            "is_compatible": self.is_compatible,
            "hardware_match": self.hardware_match,
            "gpu_compatible": self.gpu_compatible,
            "cpu_compatible": self.cpu_compatible,
            "memory_compatible": self.memory_compatible,
            "reason": self.reason,
        }


@dataclass
class UrgencyEvaluation:
    """Evaluation of a job's deadline proximity, slack time, and urgency scoring."""

    job_id: str
    has_deadline: bool
    time_to_deadline_minutes: Optional[float]
    remaining_runtime_minutes: float
    slack_time_minutes: Optional[float]
    is_missed: bool
    is_approaching: bool
    is_urgent: bool
    urgency_level: str  # "CRITICAL", "HIGH", "MEDIUM", "LOW", "NONE"
    urgency_score: float

    def to_dict(self) -> Dict[str, Any]:
        """Convert evaluation to serializable dictionary."""
        return {
            "job_id": self.job_id,
            "has_deadline": self.has_deadline,
            "time_to_deadline_minutes": self.time_to_deadline_minutes,
            "remaining_runtime_minutes": self.remaining_runtime_minutes,
            "slack_time_minutes": self.slack_time_minutes,
            "is_missed": self.is_missed,
            "is_approaching": self.is_approaching,
            "is_urgent": self.is_urgent,
            "urgency_level": self.urgency_level,
            "urgency_score": round(self.urgency_score, 2),
        }


@dataclass
class WorkloadSafetyEvaluation:
    """Evaluation of whether an active workload is protected from being preempted or interrupted."""

    is_protected: bool
    reason: str
    protection_factors: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Convert evaluation to serializable dictionary."""
        return {
            "is_protected": self.is_protected,
            "reason": self.reason,
            "protection_factors": list(self.protection_factors),
        }


@dataclass
class PreemptionEvaluation:
    """Evaluation of whether a specific running job can safely be preempted for a candidate job."""

    is_preemptible: bool
    running_job_id: str
    target_job_id: str
    resource_id: str
    reason: str
    priority_diff: int
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert evaluation to serializable dictionary."""
        return {
            "is_preemptible": self.is_preemptible,
            "running_job_id": self.running_job_id,
            "target_job_id": self.target_job_id,
            "resource_id": self.resource_id,
            "reason": self.reason,
            "priority_diff": self.priority_diff,
            "details": dict(self.details),
        }


@dataclass
class PreemptionCandidate:
    """Structured preemption candidate representing a running job that can be preempted to free a resource."""

    running_job_id: str
    running_job_name: str
    running_job_priority: JobPriority
    resource_id: str
    resource_type: ResourceType
    target_job_id: str
    target_job_priority: JobPriority
    is_safe: bool
    priority_difference: int
    slack_time_after_pause: Optional[float]
    score: float
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        """Convert candidate to serializable dictionary."""
        return {
            "running_job_id": self.running_job_id,
            "running_job_name": self.running_job_name,
            "running_job_priority": self.running_job_priority.name,
            "resource_id": self.resource_id,
            "resource_type": self.resource_type.value,
            "target_job_id": self.target_job_id,
            "target_job_priority": self.target_job_priority.name,
            "is_safe": self.is_safe,
            "priority_difference": self.priority_difference,
            "slack_time_after_pause": self.slack_time_after_pause,
            "score": round(self.score, 2),
            "reason": self.reason,
        }


# ==============================================================================
# Policy Functions
# ==============================================================================


def evaluate_resource_capacity(resource: ComputeResource, job: Job) -> CapacityEvaluation:
    """Evaluate whether a compute resource currently has sufficient capacity for a job."""
    cpu_ok = job.cpu_required <= resource.available_cpu
    mem_ok = job.memory_required_gb <= resource.available_memory_gb
    gpu_ok = job.gpu_required <= resource.available_gpu

    if resource.status in (ResourceStatus.OFFLINE, ResourceStatus.MAINTENANCE):
        return CapacityEvaluation(
            has_capacity=False,
            cpu_available=resource.available_cpu,
            cpu_required=job.cpu_required,
            cpu_sufficient=cpu_ok,
            memory_available_gb=resource.available_memory_gb,
            memory_required_gb=job.memory_required_gb,
            memory_sufficient=mem_ok,
            gpu_available=resource.available_gpu,
            gpu_required=job.gpu_required,
            gpu_sufficient=gpu_ok,
            reason=f"Resource '{resource.id}' is {resource.status.value}.",
        )

    if resource.is_occupied:
        return CapacityEvaluation(
            has_capacity=False,
            cpu_available=resource.available_cpu,
            cpu_required=job.cpu_required,
            cpu_sufficient=cpu_ok,
            memory_available_gb=resource.available_memory_gb,
            memory_required_gb=job.memory_required_gb,
            memory_sufficient=mem_ok,
            gpu_available=resource.available_gpu,
            gpu_required=job.gpu_required,
            gpu_sufficient=gpu_ok,
            reason=f"Resource '{resource.id}' is occupied by job '{resource.current_job_id}'.",
        )

    has_capacity = cpu_ok and mem_ok and gpu_ok
    reasons = []
    if not cpu_ok:
        reasons.append(f"Insufficient CPU (req: {job.cpu_required}, avail: {resource.available_cpu})")
    if not mem_ok:
        reasons.append(f"Insufficient Memory (req: {job.memory_required_gb}GB, avail: {resource.available_memory_gb}GB)")
    if not gpu_ok:
        reasons.append(f"Insufficient GPU (req: {job.gpu_required}, avail: {resource.available_gpu})")

    reason = "; ".join(reasons) if reasons else "Resource has sufficient available capacity."

    return CapacityEvaluation(
        has_capacity=has_capacity,
        cpu_available=resource.available_cpu,
        cpu_required=job.cpu_required,
        cpu_sufficient=cpu_ok,
        memory_available_gb=resource.available_memory_gb,
        memory_required_gb=job.memory_required_gb,
        memory_sufficient=mem_ok,
        gpu_available=resource.available_gpu,
        gpu_required=job.gpu_required,
        gpu_sufficient=gpu_ok,
        reason=reason,
    )


def evaluate_resource_compatibility(resource: ComputeResource, job: Job) -> CompatibilityEvaluation:
    """Evaluate whether physical node hardware attributes can ever accommodate this job."""
    cpu_compat = job.cpu_required <= resource.cpu_capacity
    mem_compat = job.memory_required_gb <= resource.memory_capacity_gb
    gpu_compat = job.gpu_required <= resource.gpu_capacity

    # GPU requirement check
    if job.gpu_required > 0 and resource.gpu_capacity <= 0:
        return CompatibilityEvaluation(
            is_compatible=False,
            hardware_match=False,
            gpu_compatible=False,
            cpu_compatible=cpu_compat,
            memory_compatible=mem_compat,
            reason=f"Job requires GPU ({job.gpu_required}), but node '{resource.id}' is CPU-only.",
        )

    is_compat = cpu_compat and mem_compat and gpu_compat
    reasons = []
    if not cpu_compat:
        reasons.append(f"CPU requirement ({job.cpu_required}) exceeds node total capacity ({resource.cpu_capacity})")
    if not mem_compat:
        reasons.append(f"Memory requirement ({job.memory_required_gb}GB) exceeds node total capacity ({resource.memory_capacity_gb}GB)")
    if not gpu_compat:
        reasons.append(f"GPU requirement ({job.gpu_required}) exceeds node total capacity ({resource.gpu_capacity})")

    reason = "; ".join(reasons) if reasons else "Node hardware is compatible with job requirements."

    return CompatibilityEvaluation(
        is_compatible=is_compat,
        hardware_match=is_compat,
        gpu_compatible=gpu_compat,
        cpu_compatible=cpu_compat,
        memory_compatible=mem_compat,
        reason=reason,
    )


def evaluate_deadline_urgency(
    job: Job,
    current_time: datetime,
    approaching_threshold_minutes: float = 30.0,
) -> UrgencyEvaluation:
    """Evaluate deadline proximity, calculate slack time, and compute deterministic urgency score."""
    remaining = job.remaining_runtime_minutes

    if job.deadline is None:
        # No deadline; urgency derived solely from priority
        score = float(job.priority.value) * 10.0
        return UrgencyEvaluation(
            job_id=job.id,
            has_deadline=False,
            time_to_deadline_minutes=None,
            remaining_runtime_minutes=remaining,
            slack_time_minutes=None,
            is_missed=False,
            is_approaching=False,
            is_urgent=False,
            urgency_level="NONE",
            urgency_score=score,
        )

    time_to_deadline = (job.deadline - current_time).total_seconds() / 60.0
    slack = round(time_to_deadline - remaining, 2)
    is_missed = time_to_deadline < 0
    is_approaching = time_to_deadline <= approaching_threshold_minutes or slack <= approaching_threshold_minutes
    is_urgent = slack <= 15.0 or (job.priority == JobPriority.CRITICAL and slack <= 30.0)

    # Determine urgency level
    if is_missed or slack <= 0.0:
        urgency_level = "CRITICAL"
    elif slack <= 15.0 or time_to_deadline <= 20.0:
        urgency_level = "HIGH"
    elif is_approaching:
        urgency_level = "MEDIUM"
    else:
        urgency_level = "LOW"

    # Deterministic urgency scoring formula:
    # Base: Priority * 100
    # Slack bonus: Higher bonus when slack is smaller
    base_score = float(job.priority.value) * 100.0
    if is_missed:
        urgency_bonus = 5000.0
    elif slack <= 0.0:
        urgency_bonus = 3000.0
    else:
        # Inverse function of slack time
        urgency_bonus = max(0.0, 1000.0 / (slack + 1.0))

    urgency_score = base_score + urgency_bonus

    return UrgencyEvaluation(
        job_id=job.id,
        has_deadline=True,
        time_to_deadline_minutes=round(time_to_deadline, 2),
        remaining_runtime_minutes=remaining,
        slack_time_minutes=slack,
        is_missed=is_missed,
        is_approaching=is_approaching,
        is_urgent=is_urgent,
        urgency_level=urgency_level,
        urgency_score=urgency_score,
    )


def compare_job_priority(job_a: Job, job_b: Job) -> int:
    """Compare priority between two jobs. Returns positive if A > B, negative if A < B, 0 if equal."""
    return job_a.priority.value - job_b.priority.value


def is_higher_priority(job_a: Job, job_b: Job) -> bool:
    """Check if job_a strictly outranks job_b in priority."""
    return job_a.priority.value > job_b.priority.value


def rank_jobs_by_priority_and_urgency(jobs: List[Job], current_time: datetime) -> List[Job]:
    """Deterministically sort jobs by:

    1. Priority descending (CRITICAL -> LOW)
    2. Urgency score descending
    3. Submitted timestamp ascending (FIFO tie-breaker)
    """
    def sort_key(job: Job) -> tuple:
        urgency = evaluate_deadline_urgency(job, current_time)
        submitted_ts = job.submitted_at.timestamp() if job.submitted_at else 0.0
        # Sort key: (-priority_value, -urgency_score, submitted_timestamp)
        return (-job.priority.value, -urgency.urgency_score, submitted_ts)

    return sorted(jobs, key=sort_key)


def evaluate_workload_protection(
    job: Job,
    current_time: datetime,
    near_completion_pct: float = 90.0,
    critical_slack_threshold_minutes: float = 10.0,
) -> WorkloadSafetyEvaluation:
    """Evaluate whether an active running workload is protected against preemption/interruption.

    Protection Rules:
    1. CRITICAL priority workloads are protected against lower/equal priority preemptions.
    2. Workloads near completion (>= 90% progress or <= 5 mins remaining) are protected to avoid wasting compute.
    3. Workloads with tight deadlines (slack <= 10 mins) are protected because pausing would trigger deadline breach.
    """
    factors = []

    # Rule 1: Critical priority
    if job.priority == JobPriority.CRITICAL:
        factors.append("Workload is designated as CRITICAL priority.")

    # Rule 2: Near completion
    if job.progress_pct >= near_completion_pct and job.elapsed_runtime_minutes > 0:
        factors.append(
            f"Workload is near completion ({job.progress_pct:.1f}% progress, {job.remaining_runtime_minutes:.1f}m remaining)."
        )
    elif job.remaining_runtime_minutes <= 5.0 and job.elapsed_runtime_minutes > 0:
        factors.append(
            f"Workload has very short remaining time ({job.remaining_runtime_minutes:.1f}m remaining)."
        )

    # Rule 3: Deadline sensitivity
    urgency = evaluate_deadline_urgency(job, current_time)
    if (
        urgency.has_deadline
        and urgency.slack_time_minutes is not None
        and urgency.slack_time_minutes <= critical_slack_threshold_minutes
    ):
        factors.append(
            f"Workload deadline is imminent with narrow slack ({urgency.slack_time_minutes:.1f}m slack)."
        )

    is_protected = len(factors) > 0
    reason = " | ".join(factors) if is_protected else "Workload is not protected and may be safely preempted if higher priority demands it."

    return WorkloadSafetyEvaluation(
        is_protected=is_protected,
        reason=reason,
        protection_factors=factors,
    )


def is_workload_protected(job: Job, current_time: datetime) -> bool:
    """Quick boolean check if a workload is protected from preemption."""
    return evaluate_workload_protection(job, current_time).is_protected


def evaluate_preemption(
    running_job: Job,
    candidate_job: Job,
    resource: ComputeResource,
    current_time: datetime,
) -> PreemptionEvaluation:
    """Evaluate whether a running job on a resource can safely be preempted by a candidate job.

    Safe Preemption Rules:
    1. Candidate job must have STRICTLY higher priority than running job.
    2. Running job must not be protected (or if protected, candidate must have significant priority dominance).
    3. The resource must be capable of accommodating the candidate job once the running job is paused.
    """
    # 1. Check priority difference
    prio_diff = candidate_job.priority.value - running_job.priority.value
    if prio_diff <= 0:
        return PreemptionEvaluation(
            is_preemptible=False,
            running_job_id=running_job.id,
            target_job_id=candidate_job.id,
            resource_id=resource.id,
            reason=(
                f"Candidate job '{candidate_job.id}' ({candidate_job.priority.name}) does not have strictly higher "
                f"priority than running job '{running_job.id}' ({running_job.priority.name})."
            ),
            priority_diff=prio_diff,
        )

    # 2. Check resource compatibility for candidate job once freed
    compat = evaluate_resource_compatibility(resource, candidate_job)
    if not compat.is_compatible:
        return PreemptionEvaluation(
            is_preemptible=False,
            running_job_id=running_job.id,
            target_job_id=candidate_job.id,
            resource_id=resource.id,
            reason=f"Resource '{resource.id}' cannot accommodate candidate job '{candidate_job.id}': {compat.reason}",
            priority_diff=prio_diff,
        )

    # 3. Check workload protection
    protection = evaluate_workload_protection(running_job, current_time)
    if protection.is_protected and candidate_job.priority != JobPriority.CRITICAL:
        return PreemptionEvaluation(
            is_preemptible=False,
            running_job_id=running_job.id,
            target_job_id=candidate_job.id,
            resource_id=resource.id,
            reason=f"Running job '{running_job.id}' is protected: {protection.reason}",
            priority_diff=prio_diff,
            details={"protection_factors": protection.protection_factors},
        )

    # If running job is CRITICAL, it cannot be preempted
    if running_job.priority == JobPriority.CRITICAL:
        return PreemptionEvaluation(
            is_preemptible=False,
            running_job_id=running_job.id,
            target_job_id=candidate_job.id,
            resource_id=resource.id,
            reason=f"Running job '{running_job.id}' is CRITICAL and cannot be preempted.",
            priority_diff=prio_diff,
        )

    # Calculate slack on running job
    running_urgency = evaluate_deadline_urgency(running_job, current_time)

    return PreemptionEvaluation(
        is_preemptible=True,
        running_job_id=running_job.id,
        target_job_id=candidate_job.id,
        resource_id=resource.id,
        reason=(
            f"Safe preemption: Running job '{running_job.id}' ({running_job.priority.name}) can be preempted "
            f"on '{resource.id}' for higher priority candidate '{candidate_job.id}' ({candidate_job.priority.name})."
        ),
        priority_diff=prio_diff,
        details={
            "running_job_slack": running_urgency.slack_time_minutes,
            "running_job_progress_pct": running_job.progress_pct,
        },
    )


def find_preemption_candidates(
    cluster_state: ClusterState,
    target_job: Job,
) -> List[PreemptionCandidate]:
    """Identify and rank all running workloads in the cluster that can safely be preempted

    to free a resource for `target_job`.
    """
    candidates: List[PreemptionCandidate] = []

    for resource in cluster_state.resources.values():
        if not resource.is_occupied:
            continue

        running_job_id = resource.current_job_id
        if not running_job_id or running_job_id not in cluster_state.jobs:
            continue

        running_job = cluster_state.jobs[running_job_id]
        if running_job.status != JobStatus.RUNNING:
            continue

        eval_result = evaluate_preemption(
            running_job=running_job,
            candidate_job=target_job,
            resource=resource,
            current_time=cluster_state.current_time,
        )

        if eval_result.is_preemptible:
            running_urgency = evaluate_deadline_urgency(running_job, cluster_state.current_time)
            
            # Deterministic preemption scoring:
            # - Higher priority difference = better preemption candidate
            # - Lower elapsed runtime = less wasted work
            # - More slack on running job = safer to pause
            prio_diff = target_job.priority.value - running_job.priority.value
            slack = running_urgency.slack_time_minutes if running_urgency.slack_time_minutes is not None else 1000.0
            elapsed_penalty = running_job.elapsed_runtime_minutes * 0.1
            score = (prio_diff * 100.0) + min(500.0, slack) - elapsed_penalty

            candidate = PreemptionCandidate(
                running_job_id=running_job.id,
                running_job_name=running_job.name,
                running_job_priority=running_job.priority,
                resource_id=resource.id,
                resource_type=resource.resource_type,
                target_job_id=target_job.id,
                target_job_priority=target_job.priority,
                is_safe=True,
                priority_difference=prio_diff,
                slack_time_after_pause=running_urgency.slack_time_minutes,
                score=score,
                reason=eval_result.reason,
            )
            candidates.append(candidate)

    # Sort candidates by score descending (best candidate first)
    candidates.sort(key=lambda c: c.score, reverse=True)
    return candidates


def evaluate_negative_preemption_constraints(
    cluster_state: ClusterState,
    target_job: Job,
) -> List[Dict[str, Any]]:
    """Perform explicit Negative Preemption Constraint Analysis across all occupied nodes.

    Evaluates why occupied nodes were or were not selected for preemption,
    capturing explicit hardware violations (VRAM, RAM, CPU) and priority constraints.
    """
    evaluations: List[Dict[str, Any]] = []

    # Calculate expected VRAM requirement
    req_vram = 0.0
    if target_job.gpu_required > 0:
        if hasattr(target_job, "vram_required_gb") and getattr(target_job, "vram_required_gb", 0) > 0:
            req_vram = float(getattr(target_job, "vram_required_gb"))
        elif "llm" in target_job.name.lower() or "crit" in target_job.name.lower() or target_job.memory_required_gb >= 64.0:
            req_vram = 80.0
        elif target_job.memory_required_gb >= 16.0:
            req_vram = 16.0
        else:
            req_vram = 16.0

    # Normalize resources dictionary
    resources_dict: Dict[str, ComputeResource] = {}
    if hasattr(cluster_state, "resources") and isinstance(cluster_state.resources, dict):
        for k, v in cluster_state.resources.items():
            if isinstance(v, ComputeResource):
                resources_dict[k] = v
            elif isinstance(v, dict):
                rid = v.get("id") or v.get("node_id") or k
                rt_val = v.get("resource_type", "GPU_T4_16GB")
                vram_val = float(v.get("vram_gb") or (80.0 if "A100" in str(rt_val) else (16.0 if "T4" in str(rt_val) else 0.0)))
                curr_job = v.get("current_job_id") or v.get("active_job_id")
                if not curr_job and isinstance(v.get("telemetry"), dict):
                    curr_job = v.get("telemetry", {}).get("current_job_id")
                node_obj = ComputeResource(
                    id=rid,
                    resource_type=ResourceType(rt_val) if rt_val in [e.value for e in ResourceType] else (ResourceType.CPU_HIGHMEM_256GB if "CPU" in str(rt_val) else ResourceType.GPU_T4_16GB),
                    cpu_capacity=float(v.get("cpu_capacity", 8.0)),
                    memory_capacity_gb=float(v.get("memory_capacity_gb", 32.0)),
                    gpu_capacity=float(v.get("gpu_capacity", 0.0 if "CPU" in str(rt_val) else 1.0)),
                    vram_gb=vram_val,
                )
                if curr_job:
                    node_obj.allocate_job(
                        curr_job,
                        float(v.get("allocated_cpu", 1.0)),
                        float(v.get("allocated_memory_gb", 4.0)),
                        float(v.get("allocated_gpu", 1.0)),
                    )
                resources_dict[rid] = node_obj
    elif isinstance(cluster_state, dict) and "resources" in cluster_state:
        res_raw = cluster_state["resources"]
        res_items = res_raw if isinstance(res_raw, list) else list(res_raw.values())
        for r in res_items:
            if isinstance(r, dict):
                rid = r.get("id") or r.get("node_id") or "node"
                rt_val = r.get("resource_type", "GPU_T4_16GB")
                vram_val = float(r.get("vram_gb") or (80.0 if "A100" in str(rt_val) else (16.0 if "T4" in str(rt_val) else 0.0)))
                curr_job = r.get("current_job_id") or r.get("active_job_id")
                if not curr_job and isinstance(r.get("telemetry"), dict):
                    curr_job = r.get("telemetry", {}).get("current_job_id")

                node_obj = ComputeResource(
                    id=rid,
                    resource_type=ResourceType(rt_val) if rt_val in [e.value for e in ResourceType] else (ResourceType.CPU_HIGHMEM_256GB if "CPU" in str(rt_val) else ResourceType.GPU_T4_16GB),
                    cpu_capacity=float(r.get("cpu_capacity", 8.0)),
                    memory_capacity_gb=float(r.get("memory_capacity_gb", 32.0)),
                    gpu_capacity=float(r.get("gpu_capacity", 0.0 if "CPU" in str(rt_val) else 1.0)),
                    vram_gb=vram_val,
                )
                if curr_job:
                    node_obj.allocate_job(
                        curr_job,
                        float(r.get("allocated_cpu", 1.0)),
                        float(r.get("allocated_memory_gb", 4.0)),
                        float(r.get("allocated_gpu", 1.0)),
                    )
                resources_dict[rid] = node_obj
            elif hasattr(r, "id"):
                resources_dict[r.id] = r

    # Normalize jobs dictionary
    jobs_dict: Dict[str, Job] = {}
    if hasattr(cluster_state, "jobs") and isinstance(cluster_state.jobs, dict):
        for k, v in cluster_state.jobs.items():
            if isinstance(v, Job):
                jobs_dict[k] = v
            elif isinstance(v, dict):
                jid = v.get("id") or v.get("job_id") or k
                try:
                    jobs_dict[jid] = Job.from_dict(v) if hasattr(Job, "from_dict") else Job(
                        id=jid,
                        name=v.get("name", "workload"),
                        workload_type=v.get("workload_type", WorkloadType.TRAINING),
                        status=JobStatus(v.get("status", "RUNNING")),
                        priority=JobPriority.from_value(v.get("priority", "HIGH")),
                        cpu_required=float(v.get("cpu_required", 1.0)),
                        memory_required_gb=float(v.get("memory_required_gb", 4.0)),
                        gpu_required=float(v.get("gpu_required", 0.0)),
                        estimated_runtime_minutes=float(v.get("estimated_runtime_minutes", 60.0)),
                        elapsed_runtime_minutes=float(v.get("elapsed_runtime_minutes", 0.0)),
                    )
                except Exception:
                    pass
    elif isinstance(cluster_state, dict):
        all_raw_jobs = []
        if "jobs" in cluster_state:
            raw = cluster_state["jobs"]
            all_raw_jobs.extend(raw if isinstance(raw, list) else list(raw.values()))
        for k in ("running_jobs", "queued_jobs", "pending_jobs", "paused_jobs"):
            if k in cluster_state:
                raw = cluster_state[k]
                all_raw_jobs.extend(raw if isinstance(raw, list) else list(raw.values()))

        for j in all_raw_jobs:
            if isinstance(j, Job):
                jobs_dict[j.id] = j
            elif isinstance(j, dict):
                jid = j.get("id") or j.get("job_id") or "job"
                try:
                    jobs_dict[jid] = Job.from_dict(j) if hasattr(Job, "from_dict") else Job(
                        id=jid,
                        name=j.get("name", "workload"),
                        workload_type=j.get("workload_type", WorkloadType.TRAINING),
                        status=JobStatus(j.get("status", "RUNNING")),
                        priority=JobPriority.from_value(j.get("priority", "HIGH")),
                        cpu_required=float(j.get("cpu_required", 1.0)),
                        memory_required_gb=float(j.get("memory_required_gb", 4.0)),
                        gpu_required=float(j.get("gpu_required", 0.0)),
                        estimated_runtime_minutes=float(j.get("estimated_runtime_minutes", 60.0)),
                        elapsed_runtime_minutes=float(j.get("elapsed_runtime_minutes", 0.0)),
                    )
                except Exception:
                    pass
            elif hasattr(j, "id"):
                jobs_dict[j.id] = j

    current_time = getattr(cluster_state, "current_time", datetime.now(timezone.utc))

    for resource in resources_dict.values():
        if not resource.is_occupied:
            if req_gpu > resource.available_gpu or req_vram > resource.vram_gb:
                avail_vram = float(resource.vram_gb)
                total_vram = float(resource.vram_gb)
                vram_deficit = max(0.0, req_vram - avail_vram)
                avail_gpu = float(resource.available_gpu)
                total_gpu = float(resource.gpu_capacity)
                gpu_deficit = max(0.0, req_gpu - avail_gpu)
                avail_cpu = float(resource.available_cpu)
                total_cpu = float(resource.cpu_capacity)
                cpu_deficit = max(0.0, req_cpu - avail_cpu)
                avail_mem = float(resource.available_memory_gb)
                total_mem = float(resource.memory_capacity_gb)
                mem_deficit = max(0.0, req_mem - avail_mem)

                violations = [
                    f"Hardware Incompatible: Node has {total_gpu:.0f} GPUs (Job requires {req_gpu:.0f} GPU / {req_vram:.1f} GB VRAM)",
                    f"VRAM Deficit: {avail_vram:.1f} GB avail / {total_vram:.1f} GB total < {req_vram:.1f} GB req (-{vram_deficit:.1f} GB deficit)",
                ]

                thought_narrative = (
                    f"Job '{target_job.id}' ({target_job.priority.name}) cannot be scheduled on '{resource.id}':\n"
                    f"- Node has {total_gpu:.0f} GPUs and {total_vram:.1f} GB VRAM < {req_vram:.1f} GB req (-{vram_deficit:.1f} GB deficit).\n"
                    f"- Node is CPU-only and cannot satisfy CUDA GPU accelerator requirements."
                )

                evaluations.append({
                    "node_id": resource.id,
                    "node_type": resource.resource_type.value if hasattr(resource.resource_type, "value") else str(resource.resource_type),
                    "running_job_id": None,
                    "running_job_name": None,
                    "running_job_priority": None,
                    "target_job_id": target_job.id,
                    "target_job_priority": target_job.priority.name,
                    "priority_allows_preemption": False,
                    "is_preemptible": False,
                    "status": "REJECTED",
                    "constraint_violations": violations,
                    "thought_narrative": thought_narrative,
                    "node_specs": {
                        "vram_gb": total_vram,
                        "memory_capacity_gb": total_mem,
                        "cpu_capacity": total_cpu,
                        "gpu_capacity": total_gpu,
                        "available_vram_gb": avail_vram,
                        "available_memory_gb": avail_mem,
                        "available_cpu": avail_cpu,
                        "available_gpu": avail_gpu,
                    },
                    "job_requirements": {
                        "vram_required_gb": req_vram,
                        "memory_required_gb": req_mem,
                        "cpu_required": req_cpu,
                        "gpu_required": req_gpu,
                    },
                    "deltas": {
                        "vram_deficit_gb": round(vram_deficit, 1),
                        "gpu_deficit": round(gpu_deficit, 1),
                        "memory_deficit_gb": round(mem_deficit, 1),
                        "cpu_deficit_cores": round(cpu_deficit, 1),
                        "reclaimable_vram_gb": 0.0,
                        "reclaimable_memory_gb": 0.0,
                        "reclaimable_cpu_cores": 0.0,
                        "reclaimable_gpu": 0.0,
                    },
                })
            continue

        running_job_id = resource.current_job_id
        if not running_job_id or running_job_id not in jobs_dict:
            continue

        running_job = jobs_dict[running_job_id]
        priority_allows = target_job.priority.value > running_job.priority.value

        avail_vram = 0.0 if (resource.is_occupied or resource.available_gpu <= 0) else float(resource.vram_gb)
        total_vram = float(resource.vram_gb)
        vram_deficit = max(0.0, req_vram - avail_vram)

        avail_gpu = float(resource.available_gpu)
        total_gpu = float(resource.gpu_capacity)
        req_gpu = float(target_job.gpu_required)
        gpu_deficit = max(0.0, req_gpu - avail_gpu)

        avail_cpu = float(resource.available_cpu)
        total_cpu = float(resource.cpu_capacity)
        req_cpu = float(target_job.cpu_required)
        cpu_deficit = max(0.0, req_cpu - avail_cpu)

        avail_mem = float(resource.available_memory_gb)
        total_mem = float(resource.memory_capacity_gb)
        req_mem = float(target_job.memory_required_gb)
        mem_deficit = max(0.0, req_mem - avail_mem)

        reclaimable_vram = float(resource.vram_gb)
        reclaimable_mem = float(resource.memory_capacity_gb)
        reclaimable_cpu = float(resource.cpu_capacity)
        reclaimable_gpu = float(resource.gpu_capacity)

        violations: List[str] = []

        # Check priority
        if not priority_allows:
            violations.append(
                f"Priority Invariant: Running job '{running_job.id}' is {running_job.priority.name} (cannot be preempted by {target_job.priority.name})"
            )

        # Quantitative Resource Delta Mandate for Violations
        if req_vram > 0 and (total_vram < req_vram):
            violations.append(
                f"VRAM: {avail_vram:.1f} GB available < {req_vram:.1f} GB required (-{vram_deficit:.1f} GB deficit)"
            )

        if req_gpu > 0 and (total_gpu < req_gpu):
            violations.append(
                f"GPUs: {avail_gpu:.1f} available < {req_gpu:.1f} required (-{gpu_deficit:.1f} deficit)"
            )

        if total_mem < req_mem:
            violations.append(
                f"RAM: {avail_mem:.1f} GB available < {req_mem:.1f} GB required (-{mem_deficit:.1f} GB deficit)"
            )

        if total_cpu < req_cpu:
            violations.append(
                f"CPU: {avail_cpu:.1f} cores available < {req_cpu:.1f} cores required (-{cpu_deficit:.1f} cores deficit)"
            )

        # Check Workload Protection
        protection = evaluate_workload_protection(running_job, current_time)
        if protection.is_protected and target_job.priority != JobPriority.CRITICAL:
            violations.append(f"Workload Protection: {protection.reason}")

        status = "REJECTED" if violations else "ACCEPTED"

        # Construct exact Thought Stream Event Template
        if priority_allows and (total_vram < req_vram or total_mem < req_mem or total_cpu < req_cpu or total_gpu < req_gpu):
            thought_narrative = (
                f"Job '{target_job.id}' ({target_job.priority.name}) cannot be scheduled on '{resource.id}':\n"
                f"- VRAM: {avail_vram:.1f} GB avail / {total_vram:.1f} GB total < {req_vram:.1f} GB req (Deficit: -{vram_deficit:.1f} GB)\n"
                f"- Preemption Analysis: Preempting active workloads on '{resource.id}' yields {reclaimable_vram:.1f} GB VRAM, which is insufficient for {req_vram:.1f} GB requirement."
            )
        elif not priority_allows:
            thought_narrative = (
                f"Job '{target_job.id}' ({target_job.priority.name}) cannot be scheduled on '{resource.id}':\n"
                f"- VRAM: {avail_vram:.1f} GB avail / {total_vram:.1f} GB total < {req_vram:.1f} GB req (-{vram_deficit:.1f} GB deficit)\n"
                f"- Preemption Analysis: Active running job '{running_job.id}' is {running_job.priority.name} priority and cannot be preempted by {target_job.priority.name}."
            )
        elif violations:
            thought_narrative = (
                f"Job '{target_job.id}' ({target_job.priority.name}) cannot be scheduled on '{resource.id}':\n"
                f"- VRAM: {avail_vram:.1f} GB avail / {total_vram:.1f} GB total < {req_vram:.1f} GB req (-{vram_deficit:.1f} GB deficit)\n"
                f"- Preemption Analysis: Preemption rejected due to constraints: {'; '.join(violations)}."
            )
        else:
            thought_narrative = (
                f"VRAM: {avail_vram:.1f} GB avail / {total_vram:.1f} GB total < {req_vram:.1f} GB req (-{vram_deficit:.1f} GB deficit)\n"
                f"Preemption Analysis: Preempting '{running_job.id}' on '{resource.id}' reclaims {reclaimable_vram:.1f} GB VRAM."
            )

        evaluations.append({
            "node_id": resource.id,
            "node_type": resource.resource_type.value if hasattr(resource.resource_type, "value") else str(resource.resource_type),
            "running_job_id": running_job.id,
            "running_job_name": running_job.name,
            "running_job_priority": running_job.priority.name,
            "target_job_id": target_job.id,
            "target_job_priority": target_job.priority.name,
            "priority_allows_preemption": priority_allows,
            "is_preemptible": (status == "ACCEPTED"),
            "status": status,
            "constraint_violations": violations,
            "thought_narrative": thought_narrative,
            "node_specs": {
                "vram_gb": total_vram,
                "memory_capacity_gb": total_mem,
                "cpu_capacity": total_cpu,
                "gpu_capacity": total_gpu,
                "available_vram_gb": avail_vram,
                "available_memory_gb": avail_mem,
                "available_cpu": avail_cpu,
                "available_gpu": avail_gpu,
            },
            "job_requirements": {
                "vram_required_gb": req_vram,
                "memory_required_gb": req_mem,
                "cpu_required": req_cpu,
                "gpu_required": req_gpu,
            },
            "deltas": {
                "vram_deficit_gb": round(vram_deficit, 1),
                "gpu_deficit": round(gpu_deficit, 1),
                "memory_deficit_gb": round(mem_deficit, 1),
                "cpu_deficit_cores": round(cpu_deficit, 1),
                "reclaimable_vram_gb": round(reclaimable_vram, 1),
                "reclaimable_memory_gb": round(reclaimable_mem, 1),
                "reclaimable_cpu_cores": round(reclaimable_cpu, 1),
                "reclaimable_gpu": round(reclaimable_gpu, 1),
            },
        })

    return evaluations


