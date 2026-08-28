"""Unit tests for DeterministicScheduler control plane operations, safety validation, and results."""

from datetime import datetime, timedelta, timezone
import pytest

from scheduler.control_plane import (
    ActionResult,
    DeterministicScheduler,
    ResourceRequirementsEstimate,
)
from scheduler.domain.enums import (
    JobPriority,
    JobStatus,
    ResourceStatus,
    ResourceType,
    WorkloadType,
)
from scheduler.domain.exceptions import JobNotFoundError
from scheduler.domain.job import Job
from scheduler.domain.resource import ComputeResource
from scheduler.simulator.simulator import ClusterSimulator


@pytest.fixture
def base_cluster():
    start_time = datetime(2026, 8, 27, 10, 0, 0, tzinfo=timezone.utc)
    sim = ClusterSimulator(start_time=start_time)

    # 1. GPU Node
    gpu_node = ComputeResource(
        id="node-gpu-1",
        resource_type=ResourceType.GPU_A100_80GB,
        cpu_capacity=16.0,
        memory_capacity_gb=64.0,
        gpu_capacity=1.0,
    )
    # 2. CPU Node
    cpu_node = ComputeResource(
        id="node-cpu-1",
        resource_type=ResourceType.CPU_STANDARD,
        cpu_capacity=8.0,
        memory_capacity_gb=32.0,
        gpu_capacity=0.0,
    )
    sim.add_resource(gpu_node)
    sim.add_resource(cpu_node)

    scheduler = DeterministicScheduler(backend=sim)
    return sim, scheduler


def test_inspect_cluster(base_cluster):
    sim, scheduler = base_cluster
    state = scheduler.inspect_cluster()
    assert state is not None
    assert len(state.resources) == 2
    assert "node-gpu-1" in state.resources
    assert "node-cpu-1" in state.resources
    assert state.overall_cpu_utilization_pct == 0.0


def test_inspect_jobs_and_inspect_job(base_cluster):
    sim, scheduler = base_cluster
    job1 = sim.create_job(
        id="j1",
        name="job-one",
        workload_type=WorkloadType.FINE_TUNING,
        priority=JobPriority.HIGH,
    )
    job2 = sim.create_job(
        id="j2",
        name="job-two",
        workload_type=WorkloadType.DATA_PREPROCESSING,
        priority=JobPriority.LOW,
    )
    sim.submit_job(job1.id)

    # Inspect all jobs
    jobs = scheduler.inspect_jobs()
    assert len(jobs) == 2

    # Filter by status
    queued_jobs = scheduler.inspect_jobs(status=JobStatus.QUEUED)
    assert len(queued_jobs) == 1
    assert queued_jobs[0].id == "j1"

    # Filter by priority
    low_jobs = scheduler.inspect_jobs(priority=JobPriority.LOW)
    assert len(low_jobs) == 1
    assert low_jobs[0].id == "j2"

    # Inspect single job
    retrieved = scheduler.inspect_job("j1")
    assert retrieved.id == "j1"
    assert retrieved.priority == JobPriority.HIGH

    with pytest.raises(JobNotFoundError):
        scheduler.inspect_job("non-existent-job")


def test_estimate_resource_requirements(base_cluster):
    sim, scheduler = base_cluster
    job = sim.create_job(
        id="job-est",
        name="est-workload",
        workload_type=WorkloadType.FINE_TUNING,
        priority=JobPriority.CRITICAL,
        cpu_required=4.0,
        memory_required_gb=16.0,
        gpu_required=1.0,
        estimated_runtime_minutes=60.0,
        deadline=sim.current_time + timedelta(minutes=120),
    )

    est: ResourceRequirementsEstimate = scheduler.estimate_resource_requirements(job.id)
    assert est.job_id == "job-est"
    assert est.requires_gpu is True
    assert est.gpu_required == 1.0
    assert est.cpu_required == 4.0
    assert est.memory_required_gb == 16.0
    assert est.compatible_resource_ids == ["node-gpu-1"]
    assert est.available_resource_ids == ["node-gpu-1"]
    assert est.is_schedulable_now is True
    assert est.urgency_level != "NONE"
    assert est.slack_time_minutes == 60.0

    # Test dict representation and subscripting
    est_dict = est.to_dict()
    assert est_dict["job_id"] == "job-est"
    assert est["requires_gpu"] is True


def test_start_job_success_and_validations(base_cluster):
    sim, scheduler = base_cluster
    job = sim.create_job(
        id="j-start",
        name="start-test",
        workload_type=WorkloadType.FINE_TUNING,
        priority=JobPriority.HIGH,
        cpu_required=4.0,
        memory_required_gb=16.0,
        gpu_required=1.0,
    )
    sim.submit_job(job.id)

    # 1. Invalid job_id
    res = scheduler.start_job("invalid-job", "node-gpu-1")
    assert res.success is False
    assert "does not exist" in res.message
    assert res["action"] == "start_job"

    # 2. Invalid resource_id
    res = scheduler.start_job(job.id, "invalid-node")
    assert res.success is False
    assert "Resource 'invalid-node' does not exist" in res.message

    # 3. Capacity violation: CPU node has 0 GPUs, job needs 1
    res = scheduler.start_job(job.id, "node-cpu-1")
    assert res.success is False
    assert "Capacity violation" in res.message
    assert "Insufficient GPU" in res.message

    # 4. Successful start
    res = scheduler.start_job(job.id, "node-gpu-1")
    assert res.success is True
    assert res.action == "start_job"
    assert res.job_id == job.id
    assert "successfully started" in res.message
    assert "job:j-start:status=RUNNING" in res.state_changes
    assert job.status == JobStatus.RUNNING
    assert job.allocated_resource_id == "node-gpu-1"

    # 5. Starting already running job
    res = scheduler.start_job(job.id, "node-gpu-1")
    assert res.success is False
    assert "already RUNNING" in res.message

    # 6. Starting on already occupied node
    job2 = sim.create_job(
        id="j-start-2",
        name="start-test-2",
        workload_type=WorkloadType.TRAINING,
        gpu_required=1.0,
    )
    sim.submit_job(job2.id)
    res = scheduler.start_job(job2.id, "node-gpu-1")
    assert res.success is False
    assert "is occupied by job 'j-start'" in res.message


def test_pause_and_resume_job(base_cluster):
    sim, scheduler = base_cluster
    job = sim.create_job(
        id="j-pause-resume",
        name="pause-resume-test",
        workload_type=WorkloadType.TRAINING,
        cpu_required=4.0,
        memory_required_gb=16.0,
        gpu_required=1.0,
        estimated_runtime_minutes=60.0,
    )
    sim.submit_job(job.id)

    # Cannot pause non-running job
    res = scheduler.pause_job(job.id)
    assert res.success is False
    assert "Only RUNNING jobs can be paused" in res.message

    # Start job
    scheduler.start_job(job.id, "node-gpu-1")

    # Pause job
    res = scheduler.pause_job(job.id)
    assert res.success is True
    assert res.action == "pause_job"
    assert job.status == JobStatus.PAUSED
    assert "job:j-pause-resume:status=PAUSED" in res.state_changes
    assert sim.resources["node-gpu-1"].status == ResourceStatus.IDLE

    # Cannot pause already paused job
    res = scheduler.pause_job(job.id)
    assert res.success is False

    # Resume job with auto-selected resource
    res = scheduler.resume_job(job.id)
    assert res.success is True
    assert res.action == "resume_job"
    assert job.status == JobStatus.RUNNING
    assert job.allocated_resource_id == "node-gpu-1"

    # Pause again and resume with explicit resource
    scheduler.pause_job(job.id)
    res = scheduler.resume_job(job.id, resource_id="node-gpu-1")
    assert res.success is True
    assert job.status == JobStatus.RUNNING


def test_change_job_priority(base_cluster):
    sim, scheduler = base_cluster
    job = sim.create_job(
        id="j-prio",
        name="priority-test",
        workload_type=WorkloadType.TRAINING,
        priority=JobPriority.LOW,
    )
    sim.submit_job(job.id)

    # Change to CRITICAL
    res = scheduler.change_job_priority(job.id, JobPriority.CRITICAL)
    assert res.success is True
    assert res.action == "change_job_priority"
    assert job.priority == JobPriority.CRITICAL

    # Change using string
    res = scheduler.change_job_priority(job.id, "HIGH")
    assert res.success is True
    assert job.priority == JobPriority.HIGH

    # Invalid priority
    res = scheduler.change_job_priority(job.id, "INVALID_PRIORITY")
    assert res.success is False
    assert "Invalid JobPriority value" in res.message

    # Invalid job
    res = scheduler.change_job_priority("unknown-job", JobPriority.HIGH)
    assert res.success is False


def test_cancel_job(base_cluster):
    sim, scheduler = base_cluster
    job = sim.create_job(
        id="j-cancel",
        name="cancel-test",
        workload_type=WorkloadType.EMBEDDING,
        cpu_required=2.0,
        memory_required_gb=8.0,
    )
    sim.submit_job(job.id)
    scheduler.start_job(job.id, "node-cpu-1")

    # Cancel running job
    res = scheduler.cancel_job(job.id, reason="User requested cancellation")
    assert res.success is True
    assert res.action == "cancel_job"
    assert job.status == JobStatus.CANCELLED
    assert sim.resources["node-cpu-1"].status == ResourceStatus.IDLE

    # History record created
    history = scheduler.inspect_job_history(job.id)
    assert len(history) == 1
    assert history[0].status == JobStatus.CANCELLED

    # Cannot cancel already cancelled job
    res = scheduler.cancel_job(job.id)
    assert res.success is False
    assert "already in terminal state" in res.message


def test_verify_job_and_verify_cluster(base_cluster):
    sim, scheduler = base_cluster
    job = sim.create_job(
        id="j-verify",
        name="verify-test",
        workload_type=WorkloadType.FINE_TUNING,
        gpu_required=1.0,
    )
    sim.submit_job(job.id)
    scheduler.start_job(job.id, "node-gpu-1")

    # Verify running job
    res = scheduler.verify_job(job.id)
    assert res.success is True
    assert res.action == "verify_job"
    assert "state (RUNNING) is consistent" in res.message

    # Verify entire cluster
    cluster_res = scheduler.verify_cluster()
    assert cluster_res.success is True

    # Artificially corrupt state to test verification failure detection
    job.allocated_resource_id = None  # Inconsistent with RUNNING status!
    corrupted_res = scheduler.verify_job(job.id)
    assert corrupted_res.success is False
    assert "allocated_resource_id is None" in corrupted_res.message


def test_action_result_structure():
    res = ActionResult.ok(
        action="start_job",
        message="Job started",
        job_id="job-1",
        state_changes=["status=RUNNING"],
        details={"node": "node-1"},
    )
    assert res.success is True
    assert bool(res) is True
    assert res["action"] == "start_job"
    assert res["job_id"] == "job-1"
    assert res["state_changes"] == ["status=RUNNING"]
    assert "action" in res

    d = res.to_dict()
    assert d["success"] is True
    assert d["action"] == "start_job"
    assert d["job_id"] == "job-1"
    assert d["message"] == "Job started"
    assert d["state_changes"] == ["status=RUNNING"]
    assert d["details"] == {"node": "node-1"}
