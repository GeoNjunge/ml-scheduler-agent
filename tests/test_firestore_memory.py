"""Unit and Integration Tests for Firestore & In-Memory Storage Repositories (Phase 5)."""

from datetime import datetime, timezone
from unittest.mock import MagicMock
import uuid
import pytest

from scheduler.agent import AgentConfig, AutonomousAgentRunner, DecisionRecord, create_scheduler_tools
from scheduler.control_plane import DeterministicScheduler
from scheduler.domain.enums import (
    JobPriority,
    JobStatus,
    ResourceStatus,
    ResourceType,
    WorkloadType,
)
from scheduler.domain.history import JobExecutionRecord
from scheduler.domain.job import Job
from scheduler.domain.resource import ComputeResource
from scheduler.events import AsyncEvent, AsyncEventType, EventProcessor
from scheduler.simulator.simulator import ClusterSimulator
from scheduler.storage import (
    FirestoreDecisionRepository,
    FirestoreEventRepository,
    FirestoreExecutionRepository,
    FirestoreJobRepository,
    FirestoreResourceRepository,
    FirestoreStorageRepository,
    InMemoryDecisionRepository,
    InMemoryEventRepository,
    InMemoryExecutionRepository,
    InMemoryJobRepository,
    InMemoryResourceRepository,
    InMemoryStorageRepository,
    sanitize_payload,
)


@pytest.fixture
def memory_repo():
    return InMemoryStorageRepository()


def test_in_memory_job_repository(memory_repo):
    job = Job(
        id="job-101",
        name="llama-finetune",
        workload_type=WorkloadType.FINE_TUNING,
        priority=JobPriority.HIGH,
        cpu_required=8.0,
        memory_required_gb=32.0,
        gpu_required=1.0,
    )

    # Save
    saved_id = memory_repo.jobs.save_job(job)
    assert saved_id == "job-101"

    # Get
    retrieved = memory_repo.jobs.get_job("job-101")
    assert retrieved is not None
    assert retrieved.name == "llama-finetune"
    assert retrieved.priority == JobPriority.HIGH

    # List with filters
    active = memory_repo.jobs.list_jobs(status=JobStatus.PENDING)
    assert len(active) == 1
    high_prio = memory_repo.jobs.list_jobs(priority=JobPriority.HIGH)
    assert len(high_prio) == 1
    low_prio = memory_repo.jobs.list_jobs(priority=JobPriority.LOW)
    assert len(low_prio) == 0

    # Delete
    assert memory_repo.jobs.delete_job("job-101") is True
    assert memory_repo.jobs.get_job("job-101") is None


def test_in_memory_resource_repository(memory_repo):
    resource = ComputeResource(
        id="node-gpu-1",
        resource_type=ResourceType.GPU_A100_80GB,
        cpu_capacity=16.0,
        memory_capacity_gb=64.0,
        gpu_capacity=1.0,
    )

    saved_id = memory_repo.resources.save_resource(resource)
    assert saved_id == "node-gpu-1"

    retrieved = memory_repo.resources.get_resource("node-gpu-1")
    assert retrieved is not None
    assert retrieved.resource_type == ResourceType.GPU_A100_80GB

    gpus = memory_repo.resources.list_resources(resource_type=ResourceType.GPU_A100_80GB)
    assert len(gpus) == 1


def test_in_memory_event_and_decision_repository(memory_repo):
    corr_id = "corr-" + str(uuid.uuid4())
    event = AsyncEvent(
        event_type=AsyncEventType.JOB_SUBMITTED,
        correlation_id=corr_id,
        payload={"job_id": "job-101", "priority": "CRITICAL"},
    )

    # Save event
    event_id = memory_repo.events.save_event(event)
    assert event_id == event.event_id

    # Retrieve event
    retrieved_evt = memory_repo.events.get_event(event_id)
    assert retrieved_evt is not None
    assert retrieved_evt["correlation_id"] == corr_id

    # Save decision record
    decision = DecisionRecord(
        correlation_id=corr_id,
        triggering_event="JOB_SUBMITTED",
        observed_state={"nodes": 1},
        selected_action="preemption",
        affected_job_id="job-101",
        affected_resource_id="node-gpu-1",
        reasoning_summary="Preempted job-001 for job-101",
        expected_outcome="job-101 running",
        actual_outcome="job-101 verified running",
        success=True,
    )

    decision_id = memory_repo.decisions.save_decision(decision)
    assert decision_id == decision.decision_id

    # Query decisions by job and correlation ID
    job_decs = memory_repo.decisions.get_job_decisions("job-101")
    assert len(job_decs) == 1
    assert job_decs[0].decision_id == decision_id

    corr_decs = memory_repo.decisions.list_decisions(correlation_id=corr_id)
    assert len(corr_decs) == 1
    assert corr_decs[0].selected_action == "preemption"


def test_execution_history_and_agent_tool_inspection(memory_repo):
    # Save prior historical runs of job-101 into ExecutionRepository
    t_start = datetime(2026, 8, 27, 8, 0, 0, tzinfo=timezone.utc)
    t_end = datetime(2026, 8, 27, 8, 45, 0, tzinfo=timezone.utc)
    rec = JobExecutionRecord(
        job_id="job-101",
        job_name="llama-finetune",
        workload_type=WorkloadType.FINE_TUNING,
        priority=JobPriority.HIGH,
        status=JobStatus.COMPLETED,
        completed_at=t_end,
        actual_runtime_minutes=45.0,
        estimated_runtime_minutes=60.0,
        cpu_used=8.0,
        memory_used_gb=32.0,
        gpu_used=1.0,
        resource_id="node-gpu-1",
        started_at=t_start,
    )
    memory_repo.executions.save_execution(rec)

    # Initialize simulator and scheduler
    sim = ClusterSimulator(start_time=t_end)
    scheduler = DeterministicScheduler(backend=sim)

    # Create tools bound to memory_repo
    tools = {t.__name__: t for t in create_scheduler_tools(scheduler, storage_repository=memory_repo)}

    # Inspect history via tool
    hist = tools["get_job_history"](job_id="job-101")
    assert len(hist) == 1
    assert hist[0]["job_id"] == "job-101"
    assert hist[0]["actual_runtime_minutes"] == 45.0
    assert hist[0]["status"] == "COMPLETED"


def test_event_processor_audit_persistence_and_idempotency(memory_repo):
    sim = ClusterSimulator()
    gpu = ComputeResource(
        id="gpu-node-1",
        resource_type=ResourceType.GPU_A100_80GB,
        cpu_capacity=16.0,
        memory_capacity_gb=64.0,
        gpu_capacity=1.0,
    )
    sim.add_resource(gpu)
    job = sim.create_job(
        id="job-rag-01",
        name="rag-indexing",
        workload_type=WorkloadType.TRAINING,
        priority=JobPriority.HIGH,
        gpu_required=1.0,
    )
    sim.submit_job(job.id)
    scheduler = DeterministicScheduler(backend=sim)
    runner = AutonomousAgentRunner(scheduler=scheduler, config=AgentConfig(use_mock=True), storage_repository=memory_repo)
    processor = EventProcessor(agent_runner=runner, storage_repository=memory_repo)

    corr_id = "corr-" + str(uuid.uuid4())
    evt = AsyncEvent(
        event_type=AsyncEventType.JOB_SUBMITTED,
        correlation_id=corr_id,
        payload={"job_id": "job-rag-01", "priority": "HIGH"},
    )

    # Process event
    decision = processor.process_event(evt)
    assert decision.success is True
    assert decision.selected_action == "start_job"

    # Verify event and decision are stored in repository
    persisted_events = memory_repo.events.list_events(correlation_id=corr_id)
    assert len(persisted_events) == 1

    persisted_decisions = memory_repo.decisions.list_decisions(correlation_id=corr_id)
    assert len(persisted_decisions) == 1
    assert persisted_decisions[0].decision_id == decision.decision_id

    # Send duplicate event -> should return persisted decision
    duplicate_evt = AsyncEvent(
        event_id=str(uuid.uuid4()),
        event_type=AsyncEventType.JOB_SUBMITTED,
        correlation_id=corr_id,
        payload={"job_id": "job-rag-01"},
    )
    second_res = processor.process_event(duplicate_evt)
    assert second_res.decision_id == decision.decision_id
    assert processor.execution_count == 1


def test_credential_safety_sanitizer():
    sensitive_dict = {
        "job_id": "job-secret-001",
        "api_key": "AIzaSySecretToken12345",
        "gemini_api_key": "sensitive-gemini-key",
        "auth_token": "bearer-xyz-token",
        "nested": {
            "password": "super-secret-password",
            "safe_metric": 42.0,
            "credentials": {"service_account": "key.json"},
        },
    }

    sanitized = sanitize_payload(sensitive_dict)
    assert "api_key" not in sanitized
    assert "gemini_api_key" not in sanitized
    assert "auth_token" not in sanitized
    assert "password" not in sanitized["nested"]
    assert "credentials" not in sanitized["nested"]
    assert sanitized["job_id"] == "job-secret-001"
    assert sanitized["nested"]["safe_metric"] == 42.0


def test_mocked_firestore_repository_operations():
    # Mock Firestore client
    mock_client = MagicMock()
    mock_coll = MagicMock()
    mock_doc = MagicMock()
    mock_client.collection.return_value = mock_coll
    mock_coll.document.return_value = mock_doc

    mock_doc.get.return_value.exists = True
    mock_doc.get.return_value.to_dict.return_value = {
        "decision_id": "dec-123",
        "triggering_event": "JOB_SUBMITTED",
        "selected_action": "start_job",
        "affected_job_id": "job-101",
        "affected_resource_id": "node-1",
        "reasoning_summary": "Started job",
        "expected_outcome": "running",
        "actual_outcome": "running",
        "success": True,
    }

    firestore_repo = FirestoreDecisionRepository(client=mock_client)
    retrieved = firestore_repo.get_decision("dec-123")
    assert retrieved is not None
    assert retrieved.decision_id == "dec-123"
    assert retrieved.selected_action == "start_job"
