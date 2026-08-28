"""Unit tests for History, Events, and ClusterState."""

from datetime import datetime, timezone

from scheduler.domain.cluster import ClusterState
from scheduler.domain.enums import EventType, JobPriority, JobStatus, ResourceType, WorkloadType
from scheduler.domain.events import Event
from scheduler.domain.history import JobExecutionRecord, WorkloadHistory
from scheduler.domain.job import Job
from scheduler.domain.resource import ComputeResource


def test_event_creation_and_serialization():
    now = datetime.now(timezone.utc)
    evt = Event(
        id="evt-1",
        event_type=EventType.JOB_SUBMITTED,
        timestamp=now,
        job_id="job-1",
        message="Job queued",
        details={"queue_position": 1},
    )
    assert evt.event_type == EventType.JOB_SUBMITTED
    data = evt.to_dict()
    assert data["id"] == "evt-1"
    assert data["event_type"] == "JOB_SUBMITTED"
    assert data["job_id"] == "job-1"
    assert data["details"]["queue_position"] == 1


def test_workload_history_analytics():
    now = datetime.now(timezone.utc)
    history = WorkloadHistory()

    rec1 = JobExecutionRecord(
        job_id="job-1",
        job_name="train-1",
        workload_type=WorkloadType.TRAINING,
        priority=JobPriority.HIGH,
        status=JobStatus.COMPLETED,
        completed_at=now,
        actual_runtime_minutes=60.0,
        estimated_runtime_minutes=60.0,
        cpu_used=4.0,
        memory_used_gb=16.0,
        gpu_used=1.0,
    )
    rec2 = JobExecutionRecord(
        job_id="job-2",
        job_name="train-2",
        workload_type=WorkloadType.TRAINING,
        priority=JobPriority.MEDIUM,
        status=JobStatus.COMPLETED,
        completed_at=now,
        actual_runtime_minutes=40.0,
        estimated_runtime_minutes=45.0,
        cpu_used=4.0,
        memory_used_gb=16.0,
        gpu_used=1.0,
    )
    rec3 = JobExecutionRecord(
        job_id="job-3",
        job_name="infer-1",
        workload_type=WorkloadType.INFERENCE,
        priority=JobPriority.LOW,
        status=JobStatus.FAILED,
        completed_at=now,
        actual_runtime_minutes=5.0,
        estimated_runtime_minutes=30.0,
        cpu_used=2.0,
        memory_used_gb=8.0,
        gpu_used=0.0,
        failure_reason="CUDA OOM",
    )

    history.add_record(rec1)
    history.add_record(rec2)
    history.add_record(rec3)

    assert len(history.records) == 3
    assert len(history.get_completed_records()) == 2
    assert len(history.get_failed_records()) == 1
    assert history.get_success_rate() == 66.67
    assert history.get_average_runtime(WorkloadType.TRAINING) == 50.0

    history_dict = history.to_dict()
    assert history_dict["total_records"] == 3
    assert history_dict["success_rate_pct"] == 66.67


def test_cluster_state_snapshot():
    now = datetime(2026, 8, 26, 12, 0, 0, tzinfo=timezone.utc)
    res1 = ComputeResource(
        id="r1",
        resource_type=ResourceType.GPU_A100_80GB,
        cpu_capacity=16.0,
        memory_capacity_gb=64.0,
        gpu_capacity=1.0,
    )
    res2 = ComputeResource(
        id="r2",
        resource_type=ResourceType.CPU_STANDARD,
        cpu_capacity=8.0,
        memory_capacity_gb=32.0,
        gpu_capacity=0.0,
    )

    job1 = Job(
        id="j1",
        name="job-running",
        workload_type=WorkloadType.TRAINING,
        status=JobStatus.RUNNING,
        cpu_required=8.0,
        memory_required_gb=32.0,
        gpu_required=1.0,
    )
    res1.allocate_job("j1", 8.0, 32.0, 1.0)

    job2 = Job(
        id="j2",
        name="job-queued",
        workload_type=WorkloadType.FINE_TUNING,
        status=JobStatus.QUEUED,
        cpu_required=4.0,
        memory_required_gb=16.0,
    )

    cluster_state = ClusterState(
        resources={"r1": res1, "r2": res2},
        jobs={"j1": job1, "j2": job2},
        queue=["j2"],
        current_time=now,
    )

    assert cluster_state.total_cpu_capacity == 24.0
    assert cluster_state.total_memory_capacity_gb == 96.0
    assert cluster_state.total_gpu_capacity == 1.0

    assert cluster_state.total_cpu_allocated == 8.0
    assert cluster_state.total_memory_allocated_gb == 32.0
    assert cluster_state.total_gpu_allocated == 1.0

    assert cluster_state.overall_cpu_utilization_pct == round((8.0 / 24.0) * 100.0, 2)
    assert cluster_state.overall_gpu_utilization_pct == 100.0

    assert len(cluster_state.running_jobs) == 1
    assert len(cluster_state.queued_jobs) == 1

    summary_str = cluster_state.summary()
    assert "Nodes: 2" in summary_str
    assert "Jobs: 1 running, 1 queued" in summary_str
