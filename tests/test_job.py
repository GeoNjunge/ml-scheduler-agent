"""Unit tests for Job domain model."""

from datetime import datetime, timedelta, timezone
import pytest

from scheduler.domain.enums import JobPriority, JobStatus, WorkloadType
from scheduler.domain.exceptions import ValidationError
from scheduler.domain.job import Job


def test_job_initialization_defaults():
    job = Job(
        id="job-1",
        name="test-job",
        workload_type=WorkloadType.TRAINING,
    )
    assert job.id == "job-1"
    assert job.name == "test-job"
    assert job.workload_type == WorkloadType.TRAINING
    assert job.status == JobStatus.PENDING
    assert job.priority == JobPriority.MEDIUM
    assert job.cpu_required == 1.0
    assert job.memory_required_gb == 4.0
    assert job.gpu_required == 0.0
    assert job.estimated_runtime_minutes == 60.0
    assert job.elapsed_runtime_minutes == 0.0
    assert job.remaining_runtime_minutes == 60.0
    assert job.progress_pct == 0.0
    assert not job.is_terminal


def test_job_string_coercion():
    job = Job(
        id="job-2",
        name="coerced-job",
        workload_type="fine_tuning",
        status="RUNNING",
        priority="HIGH",
    )
    assert job.workload_type == WorkloadType.FINE_TUNING
    assert job.status == JobStatus.RUNNING
    assert job.priority == JobPriority.HIGH


def test_job_validation_errors():
    with pytest.raises(ValidationError, match="name cannot be empty"):
        Job(id="job-bad", name="", workload_type=WorkloadType.INFERENCE)

    with pytest.raises(ValidationError, match="cpu_required must be non-negative"):
        Job(id="job-bad", name="bad", workload_type=WorkloadType.INFERENCE, cpu_required=-1.0)

    with pytest.raises(ValidationError, match="memory_required_gb must be non-negative"):
        Job(id="job-bad", name="bad", workload_type=WorkloadType.INFERENCE, memory_required_gb=-5.0)

    with pytest.raises(ValidationError, match="gpu_required must be non-negative"):
        Job(id="job-bad", name="bad", workload_type=WorkloadType.INFERENCE, gpu_required=-1.0)

    with pytest.raises(ValidationError, match="estimated_runtime_minutes must be positive"):
        Job(id="job-bad", name="bad", workload_type=WorkloadType.INFERENCE, estimated_runtime_minutes=0)


def test_job_progress_and_remaining_time():
    job = Job(
        id="job-prog",
        name="progress-test",
        workload_type=WorkloadType.TRAINING,
        estimated_runtime_minutes=100.0,
        elapsed_runtime_minutes=25.0,
    )
    assert job.remaining_runtime_minutes == 75.0
    assert job.progress_pct == 25.0

    job.elapsed_runtime_minutes = 100.0
    assert job.remaining_runtime_minutes == 0.0
    assert job.progress_pct == 100.0


def test_job_deadline_checks():
    now = datetime(2026, 8, 26, 12, 0, 0, tzinfo=timezone.utc)
    deadline = now + timedelta(minutes=45)

    job = Job(
        id="job-dl",
        name="deadline-job",
        workload_type=WorkloadType.FINE_TUNING,
        estimated_runtime_minutes=60.0,
        deadline=deadline,
    )

    # 45 minutes to deadline vs 60 minutes needed => deadline approaching / at risk
    assert job.is_deadline_approaching(now, threshold_minutes=30.0)
    assert not job.is_deadline_missed(now)

    # Move past deadline
    future = now + timedelta(minutes=50)
    assert job.is_deadline_missed(future)
    assert job.is_deadline_approaching(future)


def test_job_to_dict():
    job = Job(
        id="job-dict",
        name="dict-job",
        workload_type=WorkloadType.EMBEDDING,
        priority=JobPriority.CRITICAL,
    )
    data = job.to_dict()
    assert data["id"] == "job-dict"
    assert data["name"] == "dict-job"
    assert data["workload_type"] == "EMBEDDING"
    assert data["priority"] == "CRITICAL"
    assert data["priority_value"] == 40
