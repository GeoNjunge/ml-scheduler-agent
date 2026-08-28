"""End-to-End Scenario Test for Autonomous Agent Preemption Decision Making (Phase 3 Requirement 5).

Scenario:
- Setup: Low-priority hyperparameter sweep occupies the GPU node.
- Trigger: A critical LLM fine-tuning job is submitted.
- Agent Execution:
  1. Agent wakes up / receives trigger.
  2. Agent inspects cluster state and sees blocked critical job.
  3. Agent calls pause_job on low-priority job.
  4. Agent calls start_job on critical job targeting freed resource.
  5. Agent calls verify_job to confirm critical job is RUNNING.
  6. Returns a valid DecisionRecord.
- Assertion:
  - Low-priority job is PAUSED.
  - Critical job is RUNNING on GPU node.
  - DecisionRecord accurately logs the reasoning chain, actions, and verified outcome.
"""

from datetime import datetime, timedelta, timezone
import pytest

from scheduler.agent import AgentConfig, AutonomousAgentRunner, DecisionRecord
from scheduler.control_plane import DeterministicScheduler
from scheduler.domain.enums import (
    JobPriority,
    JobStatus,
    ResourceStatus,
    ResourceType,
    WorkloadType,
)
from scheduler.domain.resource import ComputeResource
from scheduler.simulator.simulator import ClusterSimulator


def test_autonomous_agent_preemption_scenario():
    # --------------------------------------------------------------------------
    # 1. Setup: Cluster with A100 GPU Node
    # --------------------------------------------------------------------------
    start_time = datetime(2026, 8, 27, 10, 0, 0, tzinfo=timezone.utc)
    sim = ClusterSimulator(start_time=start_time)
    scheduler = DeterministicScheduler(backend=sim)

    gpu_node = ComputeResource(
        id="node-gpu-a100-1",
        resource_type=ResourceType.GPU_A100_80GB,
        cpu_capacity=16.0,
        memory_capacity_gb=64.0,
        gpu_capacity=1.0,
    )
    sim.add_resource(gpu_node)

    # Low-priority hyperparameter sweep occupies the GPU node
    hparam_job = sim.create_job(
        id="job-hparam-sweep-001",
        name="hyperparameter-grid-search-resnet",
        workload_type=WorkloadType.TRAINING,
        priority=JobPriority.LOW,
        cpu_required=4.0,
        memory_required_gb=32.0,
        gpu_required=1.0,
        estimated_runtime_minutes=180.0,
    )
    sim.submit_job(hparam_job.id)
    scheduler.start_job(hparam_job.id, gpu_node.id)

    # Confirm initial steady state
    assert hparam_job.status == JobStatus.RUNNING
    assert gpu_node.is_occupied is True
    assert gpu_node.current_job_id == hparam_job.id

    # --------------------------------------------------------------------------
    # 2. Trigger: Critical LLM fine-tuning job is submitted
    # --------------------------------------------------------------------------
    critical_job = sim.create_job(
        id="job-llm-finetune-002",
        name="urgent-llama3-safety-alignment",
        workload_type=WorkloadType.FINE_TUNING,
        priority=JobPriority.CRITICAL,
        cpu_required=8.0,
        memory_required_gb=64.0,
        gpu_required=1.0,
        estimated_runtime_minutes=45.0,
        deadline=start_time + timedelta(minutes=60),
    )
    sim.submit_job(critical_job.id)
    assert critical_job.status == JobStatus.QUEUED

    # --------------------------------------------------------------------------
    # 3. Agent Execution: Autonomous reasoning cycle
    # --------------------------------------------------------------------------
    config = AgentConfig(use_mock=True)
    agent_runner = AutonomousAgentRunner(scheduler=scheduler, config=config)

    decision_record: DecisionRecord = agent_runner.handle_event(
        triggering_event="CRITICAL_JOB_SUBMITTED",
        context_details={"job_id": critical_job.id, "priority": "CRITICAL"},
    )

    # --------------------------------------------------------------------------
    # 4. Assertions: Cluster state and decision record verification
    # --------------------------------------------------------------------------
    # 4a. Verify cluster state
    assert hparam_job.status == JobStatus.PAUSED
    assert hparam_job.allocated_resource_id is None

    assert critical_job.status == JobStatus.RUNNING
    assert critical_job.allocated_resource_id == gpu_node.id
    assert gpu_node.status == ResourceStatus.BUSY
    assert gpu_node.current_job_id == critical_job.id

    # 4b. Verify DecisionRecord structure & fields
    assert isinstance(decision_record, DecisionRecord)
    assert decision_record.triggering_event == "CRITICAL_JOB_SUBMITTED"
    assert decision_record.selected_action == "preemption"
    assert decision_record.affected_job_id == critical_job.id
    assert decision_record.affected_resource_id == gpu_node.id
    assert decision_record.success is True

    # 4c. Verify reasoning chain and actions
    assert "Critical/high-priority job" in decision_record.reasoning_summary
    assert "Safely preempting lower-priority job" in decision_record.reasoning_summary
    assert "node-gpu-a100-1" in decision_record.reasoning_summary

    tool_names = [a.get("tool") for a in decision_record.actions_taken if "tool" in a]
    assert "get_cluster_state" in tool_names
    assert "get_valid_actions" in tool_names
    assert "pause_job" in tool_names
    assert "start_job" in tool_names
    assert "verify_job" in tool_names

    # 4d. Verify scheduler consistency check
    cluster_verif = scheduler.verify_cluster()
    assert cluster_verif.success is True
