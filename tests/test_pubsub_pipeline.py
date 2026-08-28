"""Asynchronous Pub/Sub Pipeline Integration Tests (Phase 4).

Tests:
1. Valid event handling (JOB_SUBMITTED triggers agent investigation and action).
2. Malformed event rejection (fails gracefully, records failure, does not crash runner).
3. Event idempotency (sending the same event twice results in exactly 1 execution).
4. Retry mechanism on transient failures.
5. Complete async end-to-end flow with PubSubAdapter and EventProcessor.
"""

from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock
import uuid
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
from scheduler.events import (
    AsyncEvent,
    AsyncEventType,
    EventProcessor,
    LocalInMemoryPubSub,
)
from scheduler.simulator.simulator import ClusterSimulator


@pytest.fixture
def async_cluster_setup():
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

    # Low priority job running on GPU node
    low_job = sim.create_job(
        id="job-low-prio-001",
        name="background-embedding-job",
        workload_type=WorkloadType.EMBEDDING,
        priority=JobPriority.LOW,
        cpu_required=4.0,
        memory_required_gb=32.0,
        gpu_required=1.0,
        estimated_runtime_minutes=120.0,
    )
    sim.submit_job(low_job.id)
    scheduler.start_job(low_job.id, gpu_node.id)

    # Critical job submitted to cluster
    crit_job = sim.create_job(
        id="job-crit-llm-002",
        name="critical-production-rag-finetune",
        workload_type=WorkloadType.FINE_TUNING,
        priority=JobPriority.CRITICAL,
        cpu_required=8.0,
        memory_required_gb=64.0,
        gpu_required=1.0,
        estimated_runtime_minutes=30.0,
    )
    sim.submit_job(crit_job.id)

    agent_runner = AutonomousAgentRunner(
        scheduler=scheduler,
        config=AgentConfig(use_mock=True),
    )
    processor = EventProcessor(agent_runner=agent_runner, max_retries=3)
    pubsub = LocalInMemoryPubSub(async_dispatch=False)

    return sim, scheduler, agent_runner, processor, pubsub, low_job, crit_job, gpu_node


def test_async_event_serialization():
    correlation_id = str(uuid.uuid4())
    evt = AsyncEvent(
        event_type=AsyncEventType.JOB_SUBMITTED,
        correlation_id=correlation_id,
        payload={"job_id": "job-123", "priority": "CRITICAL"},
    )

    # Dict roundtrip
    d = evt.to_dict()
    assert d["event_type"] == "JOB_SUBMITTED"
    assert d["correlation_id"] == correlation_id
    assert d["payload"]["job_id"] == "job-123"

    restored = AsyncEvent.from_dict(d)
    assert restored.event_id == evt.event_id
    assert restored.event_type == AsyncEventType.JOB_SUBMITTED
    assert restored.correlation_id == correlation_id

    # JSON roundtrip
    json_str = evt.to_json()
    assert isinstance(json_str, str)
    restored_json = AsyncEvent.from_json(json_str)
    assert restored_json.event_id == evt.event_id

    # Bytes roundtrip
    data_bytes = evt.to_bytes()
    assert isinstance(data_bytes, bytes)
    restored_bytes = AsyncEvent.from_bytes(data_bytes)
    assert restored_bytes.event_id == evt.event_id


def test_malformed_event_rejection(async_cluster_setup):
    _, _, _, processor, _, _, _, _ = async_cluster_setup

    # 1. Invalid JSON string
    res_bad_json = processor.process_raw_message("{invalid-json:")
    assert res_bad_json is None
    assert len(processor.failed_events) == 1

    # 2. Missing event_type dict
    res_missing_type = processor.process_raw_message({"payload": {"job_id": "test"}})
    assert res_missing_type is None
    assert len(processor.failed_events) == 2

    # 3. Invalid event_type value
    res_bad_type = processor.process_raw_message({"event_type": "UNKNOWN_ACTION"})
    assert res_bad_type is None
    assert len(processor.failed_events) == 3


def test_event_idempotency(async_cluster_setup):
    _, _, _, processor, _, _, crit_job, _ = async_cluster_setup

    event = AsyncEvent(
        event_type=AsyncEventType.JOB_SUBMITTED,
        payload={"job_id": crit_job.id, "priority": "CRITICAL"},
    )

    # First call: executes agent
    record_1 = processor.process_event(event)
    assert record_1.success is True
    assert record_1.selected_action == "preemption"
    assert processor.execution_count == 1

    # Second call with the same event: idempotently skipped
    record_2 = processor.process_event(event)
    assert record_2 == record_1
    assert processor.execution_count == 1  # No additional execution

    # Third call with identical correlation_id
    duplicate_corr_event = AsyncEvent(
        event_id=str(uuid.uuid4()),  # New event_id
        event_type=AsyncEventType.JOB_SUBMITTED,
        correlation_id=event.correlation_id,  # Same correlation_id
        payload={"job_id": crit_job.id},
    )
    record_3 = processor.process_event(duplicate_corr_event)
    assert record_3 == record_1
    assert processor.execution_count == 1  # Still 1 execution


def test_transient_failure_retry_mechanism(async_cluster_setup):
    _, _, agent_runner, _, _, _, _, _ = async_cluster_setup

    # Mock agent_runner.handle_event to fail twice then succeed on third attempt
    mock_call_count = 0
    real_handle_event = agent_runner.handle_event

    def flaky_handle_event(*args, **kwargs):
        nonlocal mock_call_count
        mock_call_count += 1
        if mock_call_count < 3:
            raise ConnectionResetError("Transient network timeout")
        return real_handle_event(*args, **kwargs)

    agent_runner.handle_event = flaky_handle_event
    processor = EventProcessor(agent_runner=agent_runner, max_retries=3, retry_backoff_sec=0.001)

    event = AsyncEvent(
        event_type=AsyncEventType.JOB_SUBMITTED,
        payload={"job_id": "job-crit-llm-002", "priority": "CRITICAL"},
    )

    record = processor.process_event(event)
    assert mock_call_count == 3
    assert record.success is True
    assert record.selected_action == "preemption"


def test_exhausted_retries_returns_failure_record(async_cluster_setup):
    _, _, agent_runner, _, _, _, _, _ = async_cluster_setup

    def failing_handle_event(*args, **kwargs):
        raise RuntimeError("Fatal unrecoverable error")

    agent_runner.handle_event = failing_handle_event
    processor = EventProcessor(agent_runner=agent_runner, max_retries=2, retry_backoff_sec=0.001)

    event = AsyncEvent(
        event_type=AsyncEventType.JOB_SUBMITTED,
        payload={"job_id": "job-crit-llm-002"},
    )

    record = processor.process_event(event)
    assert record.success is False
    assert record.selected_action == "event_processing_failed"
    assert "Fatal unrecoverable error" in record.reasoning_summary


def test_complete_async_pubsub_pipeline_end_to_end(async_cluster_setup):
    sim, scheduler, agent_runner, processor, pubsub, low_job, crit_job, gpu_node = async_cluster_setup

    # Track received records via subscriber
    dispatched_records = []

    def pubsub_message_handler(event: AsyncEvent):
        # Pub/Sub handler only parses, deserializes, and passes to EventProcessor
        res = processor.process_event(event)
        dispatched_records.append(res)

    # Subscribe handler to topic
    topic_name = "projects/test-project/topics/workload-events"
    sub_name = "projects/test-project/subscriptions/workload-scheduler-sub"
    pubsub.subscribe(subscription=sub_name, callback=pubsub_message_handler, topic=topic_name)

    # Construct and publish event
    correlation_id = "corr-" + str(uuid.uuid4())
    event = AsyncEvent(
        event_type=AsyncEventType.JOB_SUBMITTED,
        correlation_id=correlation_id,
        payload={"job_id": crit_job.id, "priority": "CRITICAL"},
    )

    message_id = pubsub.publish(topic=topic_name, event=event)
    assert message_id is not None

    # Verify message was received and processed
    assert len(dispatched_records) == 1
    record = dispatched_records[0]
    assert isinstance(record, DecisionRecord)
    assert record.correlation_id == correlation_id
    assert record.success is True
    assert record.selected_action == "preemption"

    # Verify cluster state transformations
    assert low_job.status == JobStatus.PAUSED
    assert low_job.allocated_resource_id is None

    assert crit_job.status == JobStatus.RUNNING
    assert crit_job.allocated_resource_id == gpu_node.id
    assert gpu_node.current_job_id == crit_job.id

    # Verify cluster invariant check
    verif = scheduler.verify_cluster()
    assert verif.success is True
