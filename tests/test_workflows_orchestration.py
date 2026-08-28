"""Unit and Integration Tests for Cloud Workflows Orchestration Layer (Phase 6)."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock
import uuid
import pytest
import yaml

from scheduler.agent import AgentConfig, AutonomousAgentRunner, DecisionRecord, create_scheduler_tools
from scheduler.control_plane import DeterministicScheduler
from scheduler.domain.enums import (
    JobPriority,
    JobStatus,
    ResourceStatus,
    ResourceType,
    WorkloadType,
)
from scheduler.domain.resource import ComputeResource
from scheduler.events import AsyncEvent, AsyncEventType, EventProcessor
from scheduler.simulator.simulator import ClusterSimulator
from scheduler.storage import InMemoryStorageRepository
from scheduler.workflows import (
    CloudWorkflowsAdapter,
    LocalWorkflowRunner,
    WorkflowAdapter,
    WorkflowExecutionResult,
    WorkflowName,
    WorkflowService,
    WorkflowStepRecord,
)


@pytest.fixture
def workflow_setup():
    start_time = datetime(2026, 8, 27, 10, 0, 0, tzinfo=timezone.utc)
    sim = ClusterSimulator(start_time=start_time)
    storage_repo = InMemoryStorageRepository()
    scheduler = DeterministicScheduler(backend=sim)
    workflow_runner = LocalWorkflowRunner(scheduler=scheduler, storage_repository=storage_repo)
    workflow_service = WorkflowService(adapter=workflow_runner)
    return sim, scheduler, storage_repo, workflow_runner, workflow_service, start_time


def test_yaml_workflow_definitions_validity():
    """Verify that the declarative YAML workflow definitions exist and are well-formed YAML."""
    yaml_dir = Path(__file__).parent.parent / "src" / "scheduler" / "workflows" / "yaml"
    assert yaml_dir.exists(), f"Directory {yaml_dir} must exist"

    reschedule_yaml = yaml_dir / "multi_step_reschedule.workflows.yaml"
    assert reschedule_yaml.exists()
    with open(reschedule_yaml, "r") as f:
        data = yaml.safe_load(f)
    assert "main" in data
    assert "steps" in data["main"]

    failure_yaml = yaml_dir / "failure_recovery.workflows.yaml"
    assert failure_yaml.exists()
    with open(failure_yaml, "r") as f:
        data = yaml.safe_load(f)
    assert "main" in data
    assert "steps" in data["main"]


def test_security_rule_rejects_unauthorized_workflows(workflow_setup):
    """Ensure that arbitrary or unauthorized workflow names are rejected immediately."""
    _, _, _, workflow_runner, workflow_service, _ = workflow_setup

    with pytest.raises(ValueError, match="Security"):
        workflow_service.run_workflow("arbitrary_malicious_script", {})

    with pytest.raises(ValueError, match="Security Rejection"):
        workflow_runner.execute_workflow("rm_rf_all", {})


def test_end_to_end_multi_step_preemption_workflow(workflow_setup):
    """Test full multi-step preemption: Validate -> Compatibility -> Pause -> Allocate -> Start -> Verify -> Record."""
    sim, scheduler, storage_repo, workflow_runner, workflow_service, start_time = workflow_setup

    # GPU Node
    gpu_node = ComputeResource(
        id="node-gpu-a100-1",
        resource_type=ResourceType.GPU_A100_80GB,
        cpu_capacity=16.0,
        memory_capacity_gb=64.0,
        gpu_capacity=1.0,
    )
    sim.add_resource(gpu_node)

    # Low priority running job
    low_job = sim.create_job(
        id="job-hparam-001",
        name="hyperparameter-search",
        workload_type=WorkloadType.TRAINING,
        priority=JobPriority.LOW,
        gpu_required=1.0,
        estimated_runtime_minutes=120.0,
    )
    sim.submit_job(low_job.id)
    scheduler.start_job(low_job.id, gpu_node.id)
    assert low_job.status == JobStatus.RUNNING

    # Critical job submitted
    crit_job = sim.create_job(
        id="job-llama-002",
        name="llama3-finetuning",
        workload_type=WorkloadType.FINE_TUNING,
        priority=JobPriority.CRITICAL,
        gpu_required=1.0,
        estimated_runtime_minutes=30.0,
        deadline=start_time + timedelta(minutes=45),
    )
    sim.submit_job(crit_job.id)
    assert crit_job.status == JobStatus.QUEUED

    corr_id = "corr-" + str(uuid.uuid4())

    # Execute multi-step reschedule workflow
    result = workflow_service.run_workflow(
        WorkflowName.MULTI_STEP_RESCHEDULE,
        {
            "target_job_id": crit_job.id,
            "target_resource_id": gpu_node.id,
            "preempt_job_id": low_job.id,
            "correlation_id": corr_id,
        },
    )

    # Check Workflow result
    assert isinstance(result, WorkflowExecutionResult)
    assert result.success is True
    assert result.status == "SUCCESS"
    assert result.correlation_id == corr_id
    assert len(result.steps) == 7

    # Verify step names in order
    step_names = [s.step_name for s in result.steps]
    assert step_names == [
        "validate_parameters",
        "validate_compatibility",
        "pause_conflicting_workload",
        "allocate_resource",
        "start_target_workload",
        "verify_invariants",
        "record_decision",
    ]

    # Verify cluster state post-workflow
    assert low_job.status == JobStatus.PAUSED
    assert crit_job.status == JobStatus.RUNNING
    assert crit_job.allocated_resource_id == gpu_node.id
    assert gpu_node.current_job_id == crit_job.id

    # Verify decision record was persisted to DecisionRepository
    decisions = storage_repo.decisions.list_decisions(correlation_id=corr_id)
    assert len(decisions) == 1
    dec = decisions[0]
    assert dec.selected_action == "multi_step_reschedule"
    assert dec.affected_job_id == crit_job.id
    assert dec.affected_resource_id == gpu_node.id
    assert dec.success is True


def test_failure_recovery_workflow(workflow_setup):
    """Test failure recovery workflow when a workload fails on a node."""
    sim, scheduler, storage_repo, workflow_runner, workflow_service, start_time = workflow_setup

    # Two GPU nodes
    gpu_1 = ComputeResource(
        id="node-gpu-1",
        resource_type=ResourceType.GPU_A100_80GB,
        cpu_capacity=16.0,
        memory_capacity_gb=64.0,
        gpu_capacity=1.0,
    )
    gpu_2 = ComputeResource(
        id="node-gpu-2",
        resource_type=ResourceType.GPU_A100_80GB,
        cpu_capacity=16.0,
        memory_capacity_gb=64.0,
        gpu_capacity=1.0,
    )
    sim.add_resource(gpu_1)
    sim.add_resource(gpu_2)

    # Job starts on gpu_1 and fails
    job = sim.create_job(
        id="job-embed-009",
        name="embedding-generation",
        workload_type=WorkloadType.EMBEDDING,
        priority=JobPriority.HIGH,
        gpu_required=1.0,
        estimated_runtime_minutes=60.0,
    )
    sim.submit_job(job.id)
    scheduler.start_job(job.id, gpu_1.id)
    sim.fail_job(job.id, failure_reason="CUDA out of memory exception")
    assert job.status == JobStatus.FAILED

    corr_id = "corr-rec-" + str(uuid.uuid4())

    # Execute failure recovery workflow targeting alternative node gpu_2
    result = workflow_service.run_workflow(
        WorkflowName.FAILURE_RECOVERY,
        {
            "failed_job_id": job.id,
            "target_resource_id": gpu_2.id,
            "correlation_id": corr_id,
        },
    )

    assert result.success is True
    assert result.status == "SUCCESS"
    assert len(result.steps) == 6

    step_names = [s.step_name for s in result.steps]
    assert step_names == [
        "inspect_failure",
        "find_alternative_resource",
        "select_recovery_action",
        "execute_recovery_action",
        "verify_recovered_state",
        "record_recovery_outcome",
    ]

    # Verify recovered job is RUNNING on gpu_2
    assert job.status == JobStatus.RUNNING
    assert job.allocated_resource_id == gpu_2.id
    assert gpu_2.current_job_id == job.id

    # Verify decision persistence
    decisions = storage_repo.decisions.list_decisions(correlation_id=corr_id)
    assert len(decisions) == 1
    assert decisions[0].selected_action == "failure_recovery"


def test_step_level_failure_halts_workflow_and_logs_decision(workflow_setup):
    """Test step-level failure handling (e.g. invalid target resource halts early)."""
    sim, scheduler, storage_repo, workflow_runner, workflow_service, _ = workflow_setup

    job = sim.create_job(
        id="job-unmet-001",
        name="massive-workload",
        workload_type=WorkloadType.TRAINING,
        priority=JobPriority.HIGH,
        gpu_required=4.0,
    )
    sim.submit_job(job.id)

    # Target resource does not exist
    corr_id = "corr-fail-" + str(uuid.uuid4())
    result = workflow_service.run_workflow(
        WorkflowName.MULTI_STEP_RESCHEDULE,
        {
            "target_job_id": job.id,
            "target_resource_id": "non-existent-node",
            "correlation_id": corr_id,
        },
    )

    assert result.success is False
    assert result.status == "FAILED"
    assert "Parameter validation failed" in result.error

    # Ensure failure decision is logged into storage repository
    decisions = storage_repo.decisions.list_decisions(correlation_id=corr_id)
    assert len(decisions) == 1
    assert decisions[0].success is False
    assert "halted" in decisions[0].reasoning_summary


def test_agent_tool_workflow_execution_and_correlation_propagation(workflow_setup):
    """Test ADK tool 'execute_reschedule_workflow' and complete correlation propagation."""
    sim, scheduler, storage_repo, workflow_runner, _, start_time = workflow_setup

    gpu_node = ComputeResource(
        id="node-gpu-v100-1",
        resource_type=ResourceType.GPU_V100_32GB,
        cpu_capacity=8.0,
        memory_capacity_gb=32.0,
        gpu_capacity=1.0,
    )
    sim.add_resource(gpu_node)

    job = sim.create_job(
        id="job-nlp-001",
        name="nlp-bert-training",
        workload_type=WorkloadType.FINE_TUNING,
        priority=JobPriority.HIGH,
        gpu_required=1.0,
    )
    sim.submit_job(job.id)

    tools = {t.__name__: t for t in create_scheduler_tools(scheduler, storage_repository=storage_repo, workflow_adapter=workflow_runner)}

    corr_id = "corr-tool-prop-" + str(uuid.uuid4())
    res = tools["execute_reschedule_workflow"](
        target_job_id=job.id,
        target_resource_id=gpu_node.id,
        preempt_job_id=None,
        correlation_id=corr_id,
    )

    assert res["status"] == "SUCCESS"
    assert res["correlation_id"] == corr_id
    assert job.status == JobStatus.RUNNING

    # Verify correlation propagation into DecisionRepository
    decisions = storage_repo.decisions.list_decisions(correlation_id=corr_id)
    assert len(decisions) == 1
    assert decisions[0].correlation_id == corr_id


def test_mocked_cloud_workflows_adapter():
    """Test CloudWorkflowsAdapter with mock client."""
    mock_client = MagicMock()
    mock_resp = MagicMock()
    mock_resp.name = "projects/test-proj/locations/us-central1/workflows/multi_step_reschedule/executions/exec-123"
    mock_client.create_execution.return_value = mock_resp

    adapter = CloudWorkflowsAdapter(project_id="test-proj", location="us-central1")
    adapter.executions_client = mock_client

    corr_id = "corr-gcp-" + str(uuid.uuid4())
    result = adapter.execute_workflow(
        WorkflowName.MULTI_STEP_RESCHEDULE,
        {"target_job_id": "job-1", "target_resource_id": "node-1", "correlation_id": corr_id},
    )

    assert result.success is True
    assert result.execution_id == mock_resp.name
    assert result.correlation_id == corr_id
    mock_client.create_execution.assert_called_once()
