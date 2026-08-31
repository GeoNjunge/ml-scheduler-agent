"""Unit tests for typed Google ADK tool wrappers."""

from datetime import datetime, timezone
import pytest

from scheduler.agent.tools import create_scheduler_tools
from scheduler.control_plane.scheduler import DeterministicScheduler
from scheduler.domain.enums import (
    JobPriority,
    JobStatus,
    ResourceStatus,
    ResourceType,
    WorkloadType,
)
from scheduler.domain.resource import ComputeResource
from scheduler.simulator.simulator import ClusterSimulator


@pytest.fixture
def tools_setup():
    start_time = datetime(2026, 8, 27, 10, 0, 0, tzinfo=timezone.utc)
    sim = ClusterSimulator(start_time=start_time)
    gpu_node = ComputeResource(
        id="node-gpu-1",
        resource_type=ResourceType.GPU_A100_80GB,
        cpu_capacity=16.0,
        memory_capacity_gb=64.0,
        gpu_capacity=1.0,
    )
    sim.add_resource(gpu_node)
    scheduler = DeterministicScheduler(backend=sim)
    tool_list = create_scheduler_tools(scheduler)
    tools = {t.__name__: t for t in tool_list}
    return sim, scheduler, tools


def test_tool_definitions_and_count(tools_setup):
    _, _, tools = tools_setup
    expected_tools = [
        "get_cluster_state",
        "get_pending_jobs",
        "get_job",
        "get_job_history",
        "estimate_resource_requirements",
        "pause_job",
        "resume_job",
        "start_job",
        "change_job_priority",
        "verify_job",
        "get_valid_actions",
        "execute_reschedule_workflow",
        "execute_failure_recovery_workflow",
        "register_compute_node",
        "list_compute_nodes",
        "toggle_compute_mode",
    ]
    for name in expected_tools:
        assert name in tools, f"Missing expected tool: {name}"
    assert len(tools) == len(expected_tools)



def test_inspection_tools(tools_setup):
    sim, scheduler, tools = tools_setup

    job = sim.create_job(
        id="j-test-1",
        name="test-workload",
        workload_type=WorkloadType.FINE_TUNING,
        priority=JobPriority.HIGH,
        gpu_required=1.0,
    )
    sim.submit_job(job.id)

    # 1. get_cluster_state
    cluster_state_dict = tools["get_cluster_state"]()
    assert isinstance(cluster_state_dict, dict)
    assert "node-gpu-1" in cluster_state_dict["resources"]
    assert "j-test-1" in cluster_state_dict["jobs"]

    # 2. get_pending_jobs
    pending = tools["get_pending_jobs"]()
    assert len(pending) == 1
    assert pending[0]["id"] == "j-test-1"

    # 3. get_job
    job_info = tools["get_job"](job_id="j-test-1")
    assert job_info["id"] == "j-test-1"
    assert job_info["priority"] == "HIGH"

    missing_job = tools["get_job"](job_id="non-existent")
    assert "error" in missing_job

    # 4. estimate_resource_requirements
    est = tools["estimate_resource_requirements"](job_id="j-test-1")
    assert est["job_id"] == "j-test-1"
    assert est["requires_gpu"] is True
    assert est["is_schedulable_now"] is True

    # 5. get_valid_actions
    valid_actions = tools["get_valid_actions"]()
    assert len(valid_actions) > 0
    assert any(a["action"] == "start_job" for a in valid_actions)


def test_mutating_tools(tools_setup):
    sim, scheduler, tools = tools_setup

    job = sim.create_job(
        id="j-mute-1",
        name="mutating-workload",
        workload_type=WorkloadType.TRAINING,
        priority=JobPriority.LOW,
        gpu_required=1.0,
    )
    sim.submit_job(job.id)

    # 1. start_job
    start_res = tools["start_job"](job_id="j-mute-1", resource_id="node-gpu-1")
    assert start_res["success"] is True
    assert start_res["action"] == "start_job"

    # 2. verify_job
    verif = tools["verify_job"](job_id="j-mute-1")
    assert verif["success"] is True

    # 3. change_job_priority
    prio_res = tools["change_job_priority"](job_id="j-mute-1", priority="CRITICAL")
    assert prio_res["success"] is True
    assert prio_res["details"]["new_priority"] == "CRITICAL"

    # 4. pause_job
    pause_res = tools["pause_job"](job_id="j-mute-1")
    assert pause_res["success"] is True
    assert pause_res["action"] == "pause_job"

    # 5. resume_job
    resume_res = tools["resume_job"](job_id="j-mute-1", resource_id="node-gpu-1")
    assert resume_res["success"] is True
    assert resume_res["action"] == "resume_job"
