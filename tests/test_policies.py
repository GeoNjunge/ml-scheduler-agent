"""Unit tests for deterministic scheduling policies, safety rules, and preemption evaluations."""

from datetime import datetime, timedelta, timezone
import pytest

from scheduler.control_plane.policies import (
    compare_job_priority,
    evaluate_deadline_urgency,
    evaluate_preemption,
    evaluate_resource_capacity,
    evaluate_resource_compatibility,
    evaluate_workload_protection,
    find_preemption_candidates,
    is_higher_priority,
    is_workload_protected,
    rank_jobs_by_priority_and_urgency,
)
from scheduler.domain.enums import (
    JobPriority,
    JobStatus,
    ResourceStatus,
    ResourceType,
    WorkloadType,
)
from scheduler.domain.job import Job
from scheduler.domain.resource import ComputeResource
from scheduler.simulator.simulator import ClusterSimulator


@pytest.fixture
def current_time():
    return datetime(2026, 8, 27, 12, 0, 0, tzinfo=timezone.utc)


def test_evaluate_resource_capacity():
    node = ComputeResource(
        id="gpu-node",
        resource_type=ResourceType.GPU_A100_80GB,
        cpu_capacity=16.0,
        memory_capacity_gb=64.0,
        gpu_capacity=1.0,
    )
    job_fitting = Job(
        id="job-fit",
        name="fitting-job",
        workload_type=WorkloadType.FINE_TUNING,
        cpu_required=8.0,
        memory_required_gb=32.0,
        gpu_required=1.0,
    )
    job_too_big = Job(
        id="job-big",
        name="oversized-job",
        workload_type=WorkloadType.TRAINING,
        cpu_required=32.0,
        memory_required_gb=128.0,
        gpu_required=2.0,
    )

    cap_ok = evaluate_resource_capacity(node, job_fitting)
    assert cap_ok.has_capacity is True
    assert cap_ok.cpu_sufficient is True
    assert cap_ok.memory_sufficient is True
    assert cap_ok.gpu_sufficient is True

    cap_fail = evaluate_resource_capacity(node, job_too_big)
    assert cap_fail.has_capacity is False
    assert cap_fail.cpu_sufficient is False
    assert cap_fail.memory_sufficient is False
    assert cap_fail.gpu_sufficient is False
    assert "Insufficient CPU" in cap_fail.reason

    # Test occupied node
    node.allocate_job(job_fitting.id, 8.0, 32.0, 1.0)
    cap_occ = evaluate_resource_capacity(node, job_fitting)
    assert cap_occ.has_capacity is False
    assert "occupied by job" in cap_occ.reason


def test_evaluate_resource_compatibility():
    gpu_node = ComputeResource(
        id="gpu-node",
        resource_type=ResourceType.GPU_A100_80GB,
        cpu_capacity=16.0,
        memory_capacity_gb=64.0,
        gpu_capacity=1.0,
    )
    cpu_node = ComputeResource(
        id="cpu-node",
        resource_type=ResourceType.CPU_STANDARD,
        cpu_capacity=8.0,
        memory_capacity_gb=32.0,
        gpu_capacity=0.0,
    )
    gpu_job = Job(
        id="gpu-job",
        name="gpu-workload",
        workload_type=WorkloadType.TRAINING,
        gpu_required=1.0,
    )
    cpu_job = Job(
        id="cpu-job",
        name="cpu-workload",
        workload_type=WorkloadType.DATA_PREPROCESSING,
        gpu_required=0.0,
        cpu_required=4.0,
        memory_required_gb=16.0,
    )

    # GPU job is compatible with GPU node, incompatible with CPU node
    assert evaluate_resource_compatibility(gpu_node, gpu_job).is_compatible is True
    cpu_compat = evaluate_resource_compatibility(cpu_node, gpu_job)
    assert cpu_compat.is_compatible is False
    assert "Job requires GPU (1.0), but node 'cpu-node' is CPU-only" in cpu_compat.reason

    # CPU job is compatible with both
    assert evaluate_resource_compatibility(cpu_node, cpu_job).is_compatible is True
    assert evaluate_resource_compatibility(gpu_node, cpu_job).is_compatible is True


def test_evaluate_deadline_urgency(current_time):
    # Job without deadline
    job_no_dl = Job(
        id="j-no-dl",
        name="no-deadline",
        workload_type=WorkloadType.TRAINING,
        priority=JobPriority.LOW,
    )
    urg_no_dl = evaluate_deadline_urgency(job_no_dl, current_time)
    assert urg_no_dl.has_deadline is False
    assert urg_no_dl.urgency_level == "NONE"
    assert urg_no_dl.is_urgent is False

    # Job with generous deadline (120 min deadline for 30 min job => 90 min slack)
    job_generous = Job(
        id="j-gen",
        name="generous",
        workload_type=WorkloadType.TRAINING,
        priority=JobPriority.MEDIUM,
        estimated_runtime_minutes=30.0,
        deadline=current_time + timedelta(minutes=120),
    )
    urg_gen = evaluate_deadline_urgency(job_generous, current_time)
    assert urg_gen.has_deadline is True
    assert urg_gen.slack_time_minutes == 90.0
    assert urg_gen.is_urgent is False

    # Job with critical tight deadline (45 min runtime, deadline in 50 min => 5 min slack!)
    job_tight = Job(
        id="j-tight",
        name="tight",
        workload_type=WorkloadType.FINE_TUNING,
        priority=JobPriority.CRITICAL,
        estimated_runtime_minutes=45.0,
        deadline=current_time + timedelta(minutes=50),
    )
    urg_tight = evaluate_deadline_urgency(job_tight, current_time)
    assert urg_tight.has_deadline is True
    assert urg_tight.slack_time_minutes == 5.0
    assert urg_tight.is_urgent is True
    assert urg_tight.urgency_level in ("CRITICAL", "HIGH")
    assert urg_tight.urgency_score > urg_gen.urgency_score


def test_priority_comparisons_and_ranking(current_time):
    job_low = Job(id="j-low", name="low", workload_type=WorkloadType.EMBEDDING, priority=JobPriority.LOW)
    job_med = Job(id="j-med", name="med", workload_type=WorkloadType.INFERENCE, priority=JobPriority.MEDIUM)
    job_crit = Job(id="j-crit", name="crit", workload_type=WorkloadType.FINE_TUNING, priority=JobPriority.CRITICAL)

    assert compare_job_priority(job_crit, job_low) > 0
    assert compare_job_priority(job_low, job_crit) < 0
    assert compare_job_priority(job_med, job_med) == 0

    assert is_higher_priority(job_crit, job_med) is True
    assert is_higher_priority(job_low, job_med) is False

    ranked = rank_jobs_by_priority_and_urgency([job_low, job_crit, job_med], current_time)
    assert [j.id for j in ranked] == ["j-crit", "j-med", "j-low"]


def test_workload_protection_policy(current_time):
    # CRITICAL workload is protected
    job_crit = Job(
        id="j-crit",
        name="crit-job",
        workload_type=WorkloadType.FINE_TUNING,
        priority=JobPriority.CRITICAL,
    )
    assert is_workload_protected(job_crit, current_time) is True

    # LOW priority workload with plenty of slack is NOT protected
    job_low = Job(
        id="j-low",
        name="low-job",
        workload_type=WorkloadType.EMBEDDING,
        priority=JobPriority.LOW,
        estimated_runtime_minutes=60.0,
        elapsed_runtime_minutes=10.0,
    )
    assert is_workload_protected(job_low, current_time) is False

    # Workload near completion (95% progress) IS protected
    job_almost_done = Job(
        id="j-done",
        name="done-job",
        workload_type=WorkloadType.TRAINING,
        priority=JobPriority.MEDIUM,
        estimated_runtime_minutes=100.0,
        elapsed_runtime_minutes=95.0,  # 95% complete
    )
    eval_prot = evaluate_workload_protection(job_almost_done, current_time)
    assert eval_prot.is_protected is True
    assert "near completion" in eval_prot.reason


def test_preemption_evaluation_and_candidate_discovery(current_time):
    sim = ClusterSimulator(start_time=current_time)
    gpu_node = ComputeResource(
        id="node-gpu-a100",
        resource_type=ResourceType.GPU_A100_80GB,
        cpu_capacity=16.0,
        memory_capacity_gb=64.0,
        gpu_capacity=1.0,
    )
    sim.add_resource(gpu_node)

    # 1. Low priority job running on GPU node
    low_job = sim.create_job(
        id="job-sweep-low",
        name="hparam-sweep",
        workload_type=WorkloadType.TRAINING,
        priority=JobPriority.LOW,
        cpu_required=4.0,
        memory_required_gb=16.0,
        gpu_required=1.0,
        estimated_runtime_minutes=120.0,
    )
    sim.submit_job(low_job.id)
    sim.start_job(low_job.id, gpu_node.id)

    # 2. Critical candidate job
    crit_job = sim.create_job(
        id="job-llm-crit",
        name="urgent-finetune",
        workload_type=WorkloadType.FINE_TUNING,
        priority=JobPriority.CRITICAL,
        cpu_required=8.0,
        memory_required_gb=32.0,
        gpu_required=1.0,
        estimated_runtime_minutes=45.0,
        deadline=current_time + timedelta(minutes=60),
    )
    sim.submit_job(crit_job.id)

    # Evaluate preemption
    p_eval = evaluate_preemption(low_job, crit_job, gpu_node, current_time)
    assert p_eval.is_preemptible is True
    assert "Safe preemption" in p_eval.reason

    # Discover preemption candidates
    cluster_state = sim.get_cluster_state()
    candidates = find_preemption_candidates(cluster_state, crit_job)
    assert len(candidates) == 1
    assert candidates[0].running_job_id == "job-sweep-low"
    assert candidates[0].resource_id == "node-gpu-a100"
    assert candidates[0].priority_difference == (JobPriority.CRITICAL.value - JobPriority.LOW.value)

    # Candidate to dict
    cand_dict = candidates[0].to_dict()
    assert cand_dict["running_job_id"] == "job-sweep-low"
    assert cand_dict["target_job_priority"] == "CRITICAL"


def test_evaluate_negative_preemption_constraints():
    """Verify evaluate_negative_preemption_constraints compiles explicit hardware violations when preemption is rejected."""
    from scheduler.control_plane.policies import evaluate_negative_preemption_constraints

    t4_node = ComputeResource(
        id="node-gpu-t4-1",
        resource_type=ResourceType.GPU_T4_16GB,
        cpu_capacity=8.0,
        memory_capacity_gb=32.0,
        gpu_capacity=1.0,
        vram_gb=16.0,
    )
    t4_node.allocate_job("job-vision-train-002", 4.0, 16.0, 1.0)

    running_job = Job(
        id="job-vision-train-002",
        name="vision-train",
        priority=JobPriority.HIGH,
        workload_type=WorkloadType.TRAINING,
        cpu_required=4.0,
        memory_required_gb=16.0,
        gpu_required=1.0,
        allocated_resource_id="node-gpu-t4-1",
        status=JobStatus.RUNNING,
    )

    crit_job = Job(
        id="job-crit-llm",
        name="urgent-llama3-crit",
        priority=JobPriority.CRITICAL,
        workload_type=WorkloadType.FINE_TUNING,
        cpu_required=16.0,
        memory_required_gb=64.0,
        gpu_required=1.0,
    )

    cluster_state = {
        "resources": [t4_node.to_dict()],
        "jobs": [running_job.to_dict(), crit_job.to_dict()],
    }

    negative_checks = evaluate_negative_preemption_constraints(cluster_state, crit_job)
    assert len(negative_checks) == 1
    t4_check = negative_checks[0]

    assert t4_check["node_id"] == "node-gpu-t4-1"
    assert t4_check["running_job_id"] == "job-vision-train-002"
    assert t4_check["running_job_priority"] == "HIGH"
    assert t4_check["target_job_priority"] == "CRITICAL"
    assert t4_check["priority_allows_preemption"] is True
    assert len(t4_check["constraint_violations"]) >= 2

    violations_str = " ".join(t4_check["constraint_violations"])
    assert "VRAM: 0.0 GB available < 80.0 GB required (-80.0 GB deficit)" in violations_str
    assert "RAM:" in violations_str and "deficit" in violations_str
    assert "CPU:" in violations_str and "deficit" in violations_str
    assert "Job 'job-crit-llm' (CRITICAL) cannot be scheduled on 'node-gpu-t4-1':" in t4_check["thought_narrative"]
    assert "- VRAM: 0.0 GB avail / 16.0 GB total < 80.0 GB req (Deficit: -80.0 GB)" in t4_check["thought_narrative"]
    assert "Preemption Analysis: Preempting active workloads on 'node-gpu-t4-1' yields 16.0 GB VRAM, which is insufficient for 80.0 GB requirement." in t4_check["thought_narrative"]
    assert t4_check["deltas"]["vram_deficit_gb"] == 80.0
    assert t4_check["deltas"]["reclaimable_vram_gb"] == 16.0



