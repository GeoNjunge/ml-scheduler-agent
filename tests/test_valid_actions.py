"""Unit tests for get_valid_actions decision query function."""

from datetime import datetime, timedelta, timezone
import pytest

from scheduler.control_plane import (
    DeterministicScheduler,
    ValidAction,
    get_valid_actions,
)
from scheduler.domain.enums import (
    JobPriority,
    JobStatus,
    ResourceType,
    WorkloadType,
)
from scheduler.domain.job import Job
from scheduler.domain.resource import ComputeResource
from scheduler.simulator.simulator import ClusterSimulator


@pytest.fixture
def test_setup():
    start_time = datetime(2026, 8, 27, 10, 0, 0, tzinfo=timezone.utc)
    sim = ClusterSimulator(start_time=start_time)
    scheduler = DeterministicScheduler(backend=sim)
    return sim, scheduler


def test_valid_actions_empty_cluster(test_setup):
    sim, scheduler = test_setup
    actions = scheduler.get_valid_actions()
    assert actions == []


def test_valid_actions_direct_starts(test_setup):
    sim, scheduler = test_setup
    gpu_node = ComputeResource(
        id="node-gpu-1",
        resource_type=ResourceType.GPU_A100_80GB,
        cpu_capacity=16.0,
        memory_capacity_gb=64.0,
        gpu_capacity=1.0,
    )
    sim.add_resource(gpu_node)

    job = sim.create_job(
        id="job-1",
        name="test-start",
        workload_type=WorkloadType.FINE_TUNING,
        gpu_required=1.0,
    )
    sim.submit_job(job.id)

    actions = scheduler.get_valid_actions()
    assert len(actions) >= 1

    start_actions = [a for a in actions if a.action == "start_job"]
    assert len(start_actions) == 1
    assert start_actions[0].job_id == "job-1"
    assert start_actions[0].resource_id == "node-gpu-1"
    assert "action" in start_actions[0]
    assert start_actions[0]["action"] == "start_job"

    # Action dictionary conversion
    a_dict = start_actions[0].to_dict()
    assert a_dict["action"] == "start_job"
    assert a_dict["job_id"] == "job-1"
    assert a_dict["resource_id"] == "node-gpu-1"


def test_valid_actions_preemption_candidate_generation(test_setup):
    sim, scheduler = test_setup
    gpu_node = ComputeResource(
        id="node-gpu-1",
        resource_type=ResourceType.GPU_A100_80GB,
        cpu_capacity=16.0,
        memory_capacity_gb=64.0,
        gpu_capacity=1.0,
    )
    sim.add_resource(gpu_node)

    # 1. Low-priority job running on GPU node
    low_job = sim.create_job(
        id="job-low",
        name="low-priority-pipeline",
        workload_type=WorkloadType.EMBEDDING,
        priority=JobPriority.LOW,
        gpu_required=1.0,
    )
    sim.submit_job(low_job.id)
    scheduler.start_job(low_job.id, gpu_node.id)

    # 2. Critical job waiting in queue
    crit_job = sim.create_job(
        id="job-crit",
        name="critical-pipeline",
        workload_type=WorkloadType.FINE_TUNING,
        priority=JobPriority.CRITICAL,
        gpu_required=1.0,
    )
    sim.submit_job(crit_job.id)

    actions = scheduler.get_valid_actions()

    # There should be a preemption action (pause_job for job-low to unblock job-crit)
    preempt_actions = [
        a for a in actions
        if a.action == "pause_job" and a.target_for_job_id == "job-crit"
    ]
    assert len(preempt_actions) == 1
    assert preempt_actions[0].job_id == "job-low"
    assert preempt_actions[0].resource_id == "node-gpu-1"
    assert "Preempt lower-priority job" in preempt_actions[0].reason


def test_valid_actions_resume_actions(test_setup):
    sim, scheduler = test_setup
    cpu_node = ComputeResource(
        id="node-cpu-1",
        resource_type=ResourceType.CPU_STANDARD,
        cpu_capacity=8.0,
        memory_capacity_gb=32.0,
        gpu_capacity=0.0,
    )
    sim.add_resource(cpu_node)

    job = sim.create_job(
        id="job-paused",
        name="paused-workload",
        workload_type=WorkloadType.DATA_PREPROCESSING,
        cpu_required=4.0,
        memory_required_gb=16.0,
        gpu_required=0.0,
    )
    sim.submit_job(job.id)
    scheduler.start_job(job.id, "node-cpu-1")
    scheduler.pause_job(job.id)

    actions = scheduler.get_valid_actions()
    resume_actions = [a for a in actions if a.action == "resume_job"]
    assert len(resume_actions) == 1
    assert resume_actions[0].job_id == "job-paused"
    assert resume_actions[0].resource_id == "node-cpu-1"
