"""Unit tests for time advancement, auto-completion, resource spikes, and deadline alerts."""

from datetime import datetime, timedelta, timezone
import pytest

from scheduler.domain.enums import EventType, JobPriority, JobStatus, ResourceStatus, ResourceType, WorkloadType
from scheduler.domain.events import Event
from scheduler.domain.exceptions import ValidationError
from scheduler.domain.resource import ComputeResource
from scheduler.simulator.simulator import ClusterSimulator


def test_time_advancement_auto_completion():
    start_time = datetime(2026, 8, 26, 8, 0, 0, tzinfo=timezone.utc)
    sim = ClusterSimulator(start_time=start_time)
    gpu = ComputeResource(
        id="gpu-1",
        resource_type=ResourceType.GPU_A100_80GB,
        cpu_capacity=16.0,
        memory_capacity_gb=64.0,
        gpu_capacity=1.0,
    )
    sim.add_resource(gpu)

    job = sim.create_job(
        id="short-job",
        name="quick-train",
        workload_type=WorkloadType.TRAINING,
        cpu_required=4.0,
        memory_required_gb=16.0,
        gpu_required=1.0,
        estimated_runtime_minutes=40.0,
    )
    sim.submit_job(job.id)
    sim.start_job(job.id, gpu.id)

    # Advance 20 minutes: job is still running (50% progress)
    sim.advance_simulated_time(20.0)
    assert sim.current_time == start_time + timedelta(minutes=20)
    assert job.status == JobStatus.RUNNING
    assert job.elapsed_runtime_minutes == 20.0
    assert job.progress_pct == 50.0
    assert gpu.status == ResourceStatus.BUSY

    # Advance another 20 minutes: job hits 40.0 mins and automatically completes
    events = sim.advance_simulated_time(20.0)
    assert sim.current_time == start_time + timedelta(minutes=40)
    assert job.status == JobStatus.COMPLETED
    assert job.elapsed_runtime_minutes == 40.0
    assert job.progress_pct == 100.0
    assert gpu.status == ResourceStatus.IDLE
    assert gpu.current_job_id is None

    # Check that JOB_COMPLETED event was emitted
    completed_events = [e for e in events if e.event_type == EventType.JOB_COMPLETED]
    assert len(completed_events) == 1
    assert completed_events[0].job_id == "short-job"


def test_deadline_approaching_event():
    start_time = datetime(2026, 8, 26, 8, 0, 0, tzinfo=timezone.utc)
    sim = ClusterSimulator(start_time=start_time)
    cpu = ComputeResource(
        id="cpu-1",
        resource_type=ResourceType.CPU_STANDARD,
        cpu_capacity=16.0,
        memory_capacity_gb=64.0,
    )
    sim.add_resource(cpu)

    # Deadline is 50 minutes away, job needs 45 minutes
    deadline = start_time + timedelta(minutes=50)
    job = sim.create_job(
        id="urgent-job",
        name="tight-deadline-job",
        workload_type=WorkloadType.FINE_TUNING,
        priority=JobPriority.CRITICAL,
        estimated_runtime_minutes=45.0,
        deadline=deadline,
    )
    sim.submit_job(job.id)

    # Initially at t=0, time to deadline is 50 mins, remaining is 45 mins. Threshold = 30 mins.
    # At t=10 mins, remaining time to deadline is 40 mins < remaining work (45 mins), so deadline warning fires!
    events = sim.advance_simulated_time(10.0, deadline_warning_threshold_minutes=30.0)
    deadline_events = [e for e in events if e.event_type == EventType.DEADLINE_APPROACHING]
    assert len(deadline_events) == 1
    assert deadline_events[0].job_id == "urgent-job"

    # Advancing more time doesn't re-emit duplicate warnings for the same job
    more_events = sim.advance_simulated_time(5.0)
    more_deadline_events = [e for e in more_events if e.event_type == EventType.DEADLINE_APPROACHING]
    assert len(more_deadline_events) == 0


def test_resource_spike_event_and_subscribers():
    sim = ClusterSimulator()
    res = ComputeResource(
        id="node-spike-test",
        resource_type=ResourceType.GPU_A100_80GB,
        cpu_capacity=16.0,
        memory_capacity_gb=64.0,
        gpu_capacity=1.0,
    )
    sim.add_resource(res)

    received_events: list[Event] = []
    sim.subscribe(lambda e: received_events.append(e))

    # Trigger spike
    sim.update_resource_utilization(
        resource_id=res.id,
        cpu_utilization=98.0,
        gpu_utilization=99.0,
        trigger_spike=True,
    )

    assert res.status == ResourceStatus.SPIKED
    assert res.cpu_utilization == 98.0
    assert res.gpu_utilization == 99.0

    spike_events = sim.get_events(EventType.RESOURCE_SPIKE)
    assert len(spike_events) == 1
    assert spike_events[0].resource_id == "node-spike-test"
    assert len(received_events) == 1
    assert received_events[0].event_type == EventType.RESOURCE_SPIKE


def test_negative_time_advancement_fails():
    sim = ClusterSimulator()
    with pytest.raises(ValidationError, match="negative minutes"):
        sim.advance_simulated_time(-5.0)
