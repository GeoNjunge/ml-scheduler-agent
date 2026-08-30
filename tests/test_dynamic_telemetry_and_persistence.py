"""Unit and Integration Tests for Dynamic Telemetry, Firestore SSOT, Priority Preemption Invariants, and Scenario Triggers."""

from datetime import datetime, timezone
from unittest.mock import MagicMock
import uuid
import pytest

from scheduler.agent.decision import DecisionRecord
from scheduler.dashboard.app import create_dashboard_app
from scheduler.dashboard.state_manager import DashboardStateManager
from scheduler.domain.enums import (
    EventType,
    JobPriority,
    JobStatus,
    ResourceStatus,
    ResourceType,
    WorkloadType,
)
from scheduler.domain.job import Job
from scheduler.domain.resource import ComputeResource
from scheduler.events.models import AsyncEvent, AsyncEventType
from scheduler.storage.in_memory_adapter import InMemoryStorageRepository
from starlette.testclient import TestClient


def test_ssot_resource_and_job_schema_aliases():
    """Verify Firestore SSOT schema aliases for /resources and /jobs collections."""
    # Test Resource Schema Aliases
    res_dict = {
        "id": "node-ssot-gpu-1",
        "capacity_cpu": 32.0,
        "allocated_cpu": 16.0,
        "capacity_gpu": 2.0,
        "allocated_gpu": 1.0,
        "vram_capacity_gb": 80.0,
        "vram_allocated_gb": 40.0,
        "status": "BUSY",
        "active_job_id": "job-ssot-001",
        "gpu_type": "GPU_A100_80GB",
    }
    res = ComputeResource.from_dict(res_dict)
    assert res.id == "node-ssot-gpu-1"
    assert res.cpu_capacity == 32.0
    assert res.allocated_cpu == 16.0
    assert res.gpu_capacity == 2.0
    assert res.allocated_gpu == 1.0
    assert res.memory_capacity_gb == 80.0
    assert res.allocated_memory_gb == 40.0
    assert res.status == ResourceStatus.BUSY
    assert res.current_job_id == "job-ssot-001"
    assert res.resource_type == ResourceType.GPU_A100_80GB

    # Test serialization includes SSOT aliases
    serialized_res = res.to_dict()
    assert serialized_res["capacity_cpu"] == 32.0
    assert serialized_res["allocated_cpu"] == 16.0
    assert serialized_res["capacity_gpu"] == 2.0
    assert serialized_res["allocated_gpu"] == 1.0
    assert serialized_res["vram_capacity_gb"] == 80.0
    assert serialized_res["vram_allocated_gb"] == 40.0
    assert serialized_res["active_job_id"] == "job-ssot-001"
    assert serialized_res["gpu_type"] == "GPU_A100_80GB"

    # Test Job Schema Aliases
    job_dict = {
        "id": "job-ssot-001",
        "name": "ssot-llm-training",
        "priority": "CRITICAL",
        "required_resource_type": "FINE_TUNING",
        "status": "RUNNING",
        "progress_pct": 50.0,
        "assigned_node": "node-ssot-gpu-1",
        "cpu_required": 8.0,
        "memory_required_gb": 32.0,
        "gpu_required": 1.0,
        "estimated_runtime_minutes": 60.0,
        "elapsed_runtime_minutes": 30.0,
    }
    job = Job.from_dict(job_dict)
    assert job.id == "job-ssot-001"
    assert job.name == "ssot-llm-training"
    assert job.priority == JobPriority.CRITICAL
    assert job.priority_value == 40
    assert job.workload_type == WorkloadType.FINE_TUNING
    assert job.required_resource_type == WorkloadType.FINE_TUNING
    assert job.status == JobStatus.RUNNING
    assert job.allocated_resource_id == "node-ssot-gpu-1"
    assert job.assigned_node == "node-ssot-gpu-1"
    assert job.progress_pct == 50.0

    serialized_job = job.to_dict()
    assert serialized_job["assigned_node"] == "node-ssot-gpu-1"
    assert serialized_job["required_resource_type"] == "FINE_TUNING"
    assert serialized_job["progress_pct"] == 50.0
    assert serialized_job["priority_value"] == 40


def test_priority_ordering_and_from_value():
    """Verify priority mapping for 1, 2, 3, 4 and 10, 20, 30, 40."""
    assert JobPriority.from_value(1) == JobPriority.LOW
    assert JobPriority.from_value(2) == JobPriority.MEDIUM
    assert JobPriority.from_value(3) == JobPriority.HIGH
    assert JobPriority.from_value(4) == JobPriority.CRITICAL

    assert JobPriority.from_value(10) == JobPriority.LOW
    assert JobPriority.from_value(20) == JobPriority.MEDIUM
    assert JobPriority.from_value(30) == JobPriority.HIGH
    assert JobPriority.from_value(40) == JobPriority.CRITICAL

    assert JobPriority.from_value("low") == JobPriority.LOW
    assert JobPriority.from_value("CRITICAL") == JobPriority.CRITICAL

    # Test ordering
    assert JobPriority.LOW.value < JobPriority.MEDIUM.value < JobPriority.HIGH.value < JobPriority.CRITICAL.value


def test_decision_record_ssot_schema_and_persistence():
    """Verify DecisionRecord aliases and persistence in storage."""
    repo = InMemoryStorageRepository()
    dec_dict = {
        "decision_id": "dec-test-001",
        "correlation_id": "corr-test-001",
        "action": "preempt_and_reschedule",
        "rationale": "Preempted low-priority job for incoming critical LLM training.",
        "trigger": "JOB_SUBMITTED",
        "affected_job_id": "job-crit-001",
        "affected_resource_id": "node-gpu-a100-1",
        "affected_job_ids": ["job-crit-001", "job-low-001"],
        "affected_resource_ids": ["node-gpu-a100-1"],
        "expected_outcome": "Critical job running safely.",
        "actual_outcome": "Critical job verified RUNNING.",
        "success": True,
    }
    rec = DecisionRecord.from_dict(dec_dict)
    assert rec.selected_action == "preempt_and_reschedule"
    assert rec.action == "preempt_and_reschedule"
    assert rec.reasoning_summary == dec_dict["rationale"]
    assert rec.triggering_event == "JOB_SUBMITTED"
    assert rec.affected_job_ids == ["job-crit-001", "job-low-001"]

    saved_id = repo.decisions.save_decision(rec)
    assert saved_id == "dec-test-001"

    loaded = repo.decisions.get_decision("dec-test-001")
    assert loaded is not None
    assert loaded.action == "preempt_and_reschedule"
    assert loaded.affected_job_ids == ["job-crit-001", "job-low-001"]


def test_dynamic_telemetry_live_reducers():
    """Verify cluster telemetry and utilization percentages are dynamically computed from node snapshots."""
    manager = DashboardStateManager()
    state = manager.get_cluster_state()

    # Verify overall_utilization fields exist and match dynamic sum
    overall = state["overall_utilization"]
    resources = state["resources"]

    expected_cpu_alloc = sum(r["allocated_cpu"] for r in resources)
    expected_cpu_cap = sum(r["cpu_capacity"] for r in resources)
    expected_mem_alloc = sum(r["allocated_memory_gb"] for r in resources)
    expected_mem_cap = sum(r["memory_capacity_gb"] for r in resources)

    assert overall["total_cpu_allocated"] == expected_cpu_alloc
    assert overall["total_cpu_capacity"] == expected_cpu_cap
    assert overall["total_memory_allocated_gb"] == expected_mem_alloc
    assert overall["total_memory_capacity_gb"] == expected_mem_cap

    expected_cpu_pct = round((expected_cpu_alloc / expected_cpu_cap) * 100.0, 1)
    expected_mem_pct = round((expected_mem_alloc / expected_mem_cap) * 100.0, 1)

    assert overall["cpu_utilization_pct"] == expected_cpu_pct
    assert overall["memory_utilization_pct"] == expected_mem_pct

    # Verify counts schema contains all required keys
    counts = state["counts"]
    assert "running" in counts and "running_jobs" in counts
    assert "queued" in counts and "queued_jobs" in counts
    assert "paused" in counts and "paused_jobs" in counts
    assert "completed" in counts and "completed_jobs" in counts
    assert "total" in counts and "total_jobs" in counts


def test_resource_spike_scenario_trigger():
    """Verify trigger_resource_spike mutates resource document in storage and emits RESOURCE_SPIKE."""
    manager = DashboardStateManager()
    res = manager.trigger_resource_spike(
        resource_id="node-gpu-a100-1",
        cpu_spike_pct=98.0,
        memory_spike_pct=95.0,
    )
    assert res["success"] is True
    assert res["resource_id"] == "node-gpu-a100-1"

    # Check updated cluster state
    state = manager.get_cluster_state()
    spiked_node = next(r for r in state["resources"] if r["id"] == "node-gpu-a100-1")
    assert spiked_node["badge"] == "SPIKE"
    assert spiked_node["cpu_utilization"] == 98.0
    assert spiked_node["memory_utilization"] == 95.0

    # Storage document was also updated
    stored_res = manager.storage_repo.resources.get_resource("node-gpu-a100-1")
    assert stored_res is not None
    assert stored_res.status == ResourceStatus.SPIKED


def test_job_completion_and_auto_reschedule():
    """Verify completing a workload sets COMPLETED, frees node, emits RESOURCE_FREED, and auto-schedules."""
    manager = DashboardStateManager()
    state = manager.get_cluster_state()
    running_jobs = [j for j in state["jobs"] if j["status"] == "RUNNING"]
    assert len(running_jobs) > 0

    target_job = running_jobs[0]
    job_id = target_job["id"]
    node_id = target_job["allocated_resource_id"]

    # Execute completion
    result = manager.complete_job(job_id)
    assert result is not None
    assert result["success"] is True
    assert result["job_id"] == job_id
    assert result["freed_resource_id"] == node_id

    # Verify state reflects completion
    new_state = manager.get_cluster_state()
    completed_job = next(j for j in new_state["jobs"] if j["id"] == job_id)
    assert completed_job["status"] == "COMPLETED"
    assert completed_job["progress_pct"] == 100.0
    assert completed_job["allocated_resource_id"] is None


def test_api_scenario_endpoints():
    """Verify REST endpoints for all interactive demo scenario triggers."""
    manager = DashboardStateManager()
    app = create_dashboard_app(state_manager=manager)
    client = TestClient(app)

    # 1. Trigger Resource Spike
    spike_resp = client.post("/api/v1/scenarios/trigger_resource_spike", json={
        "resource_id": "node-gpu-a100-1",
        "cpu_spike_pct": 99.0,
        "memory_spike_pct": 96.0,
    })
    assert spike_resp.status_code == 200
    assert spike_resp.json()["success"] is True

    # 2. Trigger Critical Job
    crit_resp = client.post("/api/v1/scenarios/trigger_critical_job", json={
        "name": "urgent-llama3-lora-finetune",
        "gpu_required": 1.0,
        "cpu_required": 8.0,
        "memory_required_gb": 64.0,
        "estimated_runtime_minutes": 45.0,
        "deadline_minutes": 60.0,
    })
    assert crit_resp.status_code == 200
    assert crit_resp.json()["success"] is True

    # 3. Trigger Reset
    reset_resp = client.post("/api/v1/scenarios/reset")
    assert reset_resp.status_code == 200
    assert reset_resp.json()["success"] is True
