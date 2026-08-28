"""Unit tests for ClusterSimulator operations, lifecycles, and state transitions."""

from datetime import datetime, timezone
import pytest

from scheduler.domain.enums import (
    EventType,
    JobPriority,
    JobStatus,
    ResourceStatus,
    ResourceType,
    WorkloadType,
)
from scheduler.domain.exceptions import (
    InvalidStateTransitionError,
    JobNotFoundError,
    ResourceCapacityError,
    ResourceNotFoundError,
    ResourceUnavailableError,
    ValidationError,
)
from scheduler.domain.job import Job
from scheduler.domain.resource import ComputeResource
from scheduler.simulator.simulator import ClusterSimulator


@pytest.fixture
def base_simulator() -> ClusterSimulator:
    start_time = datetime(2026, 8, 26, 10, 0, 0, tzinfo=timezone.utc)
    sim = ClusterSimulator(start_time=start_time)
    gpu_res = ComputeResource(
        id="gpu-node-1",
        resource_type=ResourceType.GPU_A100_80GB,
        cpu_capacity=16.0,
        memory_capacity_gb=64.0,
        gpu_capacity=1.0,
    )
    cpu_res = ComputeResource(
        id="cpu-node-1",
        resource_type=ResourceType.CPU_STANDARD,
        cpu_capacity=8.0,
        memory_capacity_gb=32.0,
        gpu_capacity=0.0,
    )
    sim.add_resource(gpu_res)
    sim.add_resource(cpu_res)
    return sim


def test_job_submission_lifecycle(base_simulator: ClusterSimulator):
    sim = base_simulator
    job = sim.create_job(
        id="job-1",
        name="test-llm-job",
        workload_type=WorkloadType.FINE_TUNING,
        priority=JobPriority.HIGH,
        cpu_required=4.0,
        memory_required_gb=16.0,
        gpu_required=1.0,
        estimated_runtime_minutes=60.0,
    )
    assert job.status == JobStatus.PENDING
    assert job.id in sim.jobs
    assert job.id not in sim.queue

    # Submit job
    submitted = sim.submit_job("job-1")
    assert submitted.status == JobStatus.QUEUED
    assert submitted.submitted_at == sim.current_time
    assert sim.queue == ["job-1"]

    events = sim.get_events(EventType.JOB_SUBMITTED)
    assert len(events) == 1
    assert events[0].job_id == "job-1"


def test_full_job_lifecycle_pause_resume_complete(base_simulator: ClusterSimulator):
    sim = base_simulator
    job = sim.create_job(
        id="lifecycle-job",
        name="full-cycle",
        workload_type=WorkloadType.TRAINING,
        priority=JobPriority.HIGH,
        cpu_required=8.0,
        memory_required_gb=32.0,
        gpu_required=1.0,
        estimated_runtime_minutes=120.0,
    )
    sim.submit_job(job.id)

    # 1. Start Job
    sim.start_job(job.id, "gpu-node-1")
    assert job.status == JobStatus.RUNNING
    assert job.allocated_resource_id == "gpu-node-1"
    assert job.started_at == sim.current_time
    assert job.id not in sim.queue
    assert sim.resources["gpu-node-1"].status == ResourceStatus.BUSY
    assert sim.resources["gpu-node-1"].allocated_gpu == 1.0

    # 2. Advance time 30 mins
    sim.advance_simulated_time(30.0)
    assert job.elapsed_runtime_minutes == 30.0
    assert job.remaining_runtime_minutes == 90.0

    # 3. Pause Job (e.g. for preemption)
    sim.pause_job(job.id)
    assert job.status == JobStatus.PAUSED
    assert job.allocated_resource_id is None
    assert sim.resources["gpu-node-1"].status == ResourceStatus.IDLE
    assert sim.resources["gpu-node-1"].allocated_gpu == 0.0

    # 4. Resume Job on same resource
    sim.resume_job(job.id, "gpu-node-1")
    assert job.status == JobStatus.RUNNING
    assert job.allocated_resource_id == "gpu-node-1"
    assert sim.resources["gpu-node-1"].status == ResourceStatus.BUSY

    # 5. Complete Job
    sim.complete_job(job.id)
    assert job.status == JobStatus.COMPLETED
    assert job.completed_at == sim.current_time
    assert sim.resources["gpu-node-1"].status == ResourceStatus.IDLE

    # History record verification
    history_records = sim.history.get_records(job_id=job.id)
    assert len(history_records) == 1
    record = history_records[0]
    assert record.status == JobStatus.COMPLETED
    assert record.actual_runtime_minutes == 30.0


def test_job_failure_flow(base_simulator: ClusterSimulator):
    sim = base_simulator
    job = sim.create_job(
        id="job-fail-test",
        name="unstable-job",
        workload_type=WorkloadType.INFERENCE,
        cpu_required=2.0,
        memory_required_gb=8.0,
    )
    sim.submit_job(job.id)
    sim.start_job(job.id, "cpu-node-1")

    # Fail job
    sim.fail_job(job.id, failure_reason="CUDA Driver crash / GPU OOM")
    assert job.status == JobStatus.FAILED
    assert job.failure_reason == "CUDA Driver crash / GPU OOM"
    assert job.allocated_resource_id is None
    assert sim.resources["cpu-node-1"].status == ResourceStatus.IDLE

    fail_events = sim.get_events(EventType.JOB_FAILED)
    assert len(fail_events) == 1
    assert fail_events[0].details["failure_reason"] == "CUDA Driver crash / GPU OOM"

    failed_records = sim.history.get_failed_records()
    assert len(failed_records) == 1
    assert failed_records[0].failure_reason == "CUDA Driver crash / GPU OOM"


def test_resource_capacity_rejections(base_simulator: ClusterSimulator):
    sim = base_simulator
    # GPU node only has 1 GPU, 64 GB RAM, 16 CPUs
    giant_job = sim.create_job(
        id="giant-job",
        name="too-large",
        workload_type=WorkloadType.TRAINING,
        cpu_required=32.0,  # Exceeds 16
        memory_required_gb=128.0,  # Exceeds 64
        gpu_required=2.0,  # Exceeds 1
    )
    sim.submit_job(giant_job.id)

    with pytest.raises(ResourceCapacityError):
        sim.start_job(giant_job.id, "gpu-node-1")


def test_invalid_state_transitions(base_simulator: ClusterSimulator):
    sim = base_simulator
    job = sim.create_job(
        id="job-state",
        name="state-transitions",
        workload_type=WorkloadType.TRAINING,
        cpu_required=2.0,
        memory_required_gb=8.0,
    )

    # Cannot pause or resume a PENDING job
    with pytest.raises(InvalidStateTransitionError, match="Only RUNNING jobs can be paused"):
        sim.pause_job(job.id)

    with pytest.raises(InvalidStateTransitionError, match="Only PAUSED jobs can be resumed"):
        sim.resume_job(job.id)

    # Submit job
    sim.submit_job(job.id)
    with pytest.raises(InvalidStateTransitionError, match="already QUEUED"):
        sim.submit_job(job.id)

    # Start job
    sim.start_job(job.id, "cpu-node-1")
    with pytest.raises(InvalidStateTransitionError, match="already RUNNING"):
        sim.start_job(job.id, "cpu-node-1")
    with pytest.raises(InvalidStateTransitionError, match="already RUNNING"):
        sim.submit_job(job.id)

    # Complete job
    sim.complete_job(job.id)

    # Cannot start/pause/resume/complete/fail completed job
    with pytest.raises(InvalidStateTransitionError):
        sim.start_job(job.id, "cpu-node-1")
    with pytest.raises(InvalidStateTransitionError):
        sim.pause_job(job.id)
    with pytest.raises(InvalidStateTransitionError):
        sim.resume_job(job.id)
    with pytest.raises(InvalidStateTransitionError):
        sim.complete_job(job.id)
    with pytest.raises(InvalidStateTransitionError):
        sim.fail_job(job.id, "Reason")


def test_not_found_errors(base_simulator: ClusterSimulator):
    sim = base_simulator
    with pytest.raises(JobNotFoundError):
        sim.get_job("non-existent-job")

    with pytest.raises(JobNotFoundError):
        sim.submit_job("non-existent-job")

    with pytest.raises(JobNotFoundError):
        sim.start_job("job-does-not-exist", "gpu-node-1")

    with pytest.raises(ResourceNotFoundError):
        sim.get_resource("non-existent-resource")

    # Valid job, non-existent resource
    job = sim.create_job(id="existing-job", name="test", workload_type=WorkloadType.TRAINING)
    with pytest.raises(ResourceNotFoundError):
        sim.start_job(job.id, "non-existent-resource")


def test_bulk_operations(base_simulator: ClusterSimulator):
    sim = base_simulator
    # Create bulk
    jobs = sim.create_jobs([
        {"id": "b1", "name": "bulk-1", "workload_type": "training", "cpu_required": 2.0, "memory_required_gb": 4.0},
        {"id": "b2", "name": "bulk-2", "workload_type": "inference", "cpu_required": 2.0, "memory_required_gb": 4.0},
    ])
    assert len(jobs) == 2

    # Submit bulk
    submitted = sim.submit_jobs(["b1", "b2"])
    assert len(submitted) == 2
    assert sim.queue == ["b1", "b2"]


def test_resume_auto_resource_selection(base_simulator: ClusterSimulator):
    sim = base_simulator
    job = sim.create_job(
        id="auto-resume-job",
        name="auto-resume",
        workload_type=WorkloadType.TRAINING,
        cpu_required=4.0,
        memory_required_gb=16.0,
        gpu_required=1.0,
    )
    sim.submit_job(job.id)
    sim.start_job(job.id, "gpu-node-1")
    sim.pause_job(job.id)

    # Resume without specifying resource_id (should find available gpu-node-1)
    sim.resume_job(job.id)
    assert job.status == JobStatus.RUNNING
    assert job.allocated_resource_id == "gpu-node-1"


def test_resume_fails_when_no_resource_available(base_simulator: ClusterSimulator):
    sim = base_simulator
    job1 = sim.create_job(id="j1", name="j1", workload_type="training", gpu_required=1.0)
    job2 = sim.create_job(id="j2", name="j2", workload_type="training", gpu_required=1.0)

    sim.submit_jobs([job1.id, job2.id])
    sim.start_job(job1.id, "gpu-node-1")

    # Start and pause job2
    # First we need to temporarily pause j1 or start j2 on a resource that exists
    # If gpu-node-1 is occupied by j1, job2 cannot start or resume on it
    job2.status = JobStatus.PAUSED

    with pytest.raises(ResourceUnavailableError, match="No available resource"):
        sim.resume_job(job2.id)


def test_job_priority_ordering():
    assert JobPriority.CRITICAL > JobPriority.HIGH
    assert JobPriority.HIGH > JobPriority.MEDIUM
    assert JobPriority.MEDIUM > JobPriority.LOW
    assert JobPriority.from_value("CRITICAL") == JobPriority.CRITICAL
    assert JobPriority.from_value(40) == JobPriority.CRITICAL
    with pytest.raises(ValueError):
        JobPriority.from_value("NON_EXISTENT")
