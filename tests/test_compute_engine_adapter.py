"""Integration and Unit Tests for Google Cloud Compute Engine VM Workload Adapter.

Verifies:
1. Conformance with ClusterBackend protocol.
2. VMSchedulerDaemon state management and YAML persistence.
3. ComputeEngineAdapter REST operations, error translations, and telemetry.
4. Seamless backend switching between ClusterSimulator and ComputeEngineAdapter with zero control plane changes.
5. End-to-end autonomous agent preemption and Cloud Workflows orchestration on top of Compute Engine VM adapter.
6. Process telemetry and lifecycle reconciliation.
"""

from datetime import datetime, timedelta, timezone
import os
import tempfile
import uuid
import pytest
import yaml

from scheduler.agent.decision import DecisionRecord
from scheduler.agent.runner import AutonomousAgentRunner
from scheduler.agent.tools import create_scheduler_tools
from scheduler.compute_engine.compute_engine_adapter import ComputeEngineAdapter
from scheduler.compute_engine.daemon import VMSchedulerDaemon, create_vm_app
from scheduler.control_plane.backend import ClusterBackend
from scheduler.control_plane.factory import get_backend
from scheduler.control_plane.scheduler import DeterministicScheduler
from scheduler.domain.cluster import ClusterState
from scheduler.domain.enums import (
    JobPriority,
    JobStatus,
    ResourceStatus,
    ResourceType,
    WorkloadType,
)
from scheduler.domain.exceptions import (
    InvalidStateTransitionError,
    JobNotFoundError,
    ResourceCapacityError,
    ResourceNotFoundError,
)
from scheduler.domain.job import Job
from scheduler.domain.resource import ComputeResource
from scheduler.storage.in_memory_adapter import InMemoryStorageRepository
from scheduler.workflows.models import WorkflowName
from scheduler.workflows.service import WorkflowService
from scheduler.workflows.workflow_adapter import LocalWorkflowRunner


@pytest.fixture
def vm_environment():
    """Fixture providing an isolated temporary state directory, daemon, FastAPI app, and adapter."""
    with tempfile.TemporaryDirectory() as temp_dir:
        daemon = VMSchedulerDaemon(state_dir=temp_dir)
        app = create_vm_app(daemon=daemon)
        adapter = ComputeEngineAdapter(base_url="http://test-vm:8080", app=app)
        yield {
            "state_dir": temp_dir,
            "daemon": daemon,
            "app": app,
            "adapter": adapter,
        }
        adapter.close()


def test_backend_protocol_conformance(vm_environment):
    """Verify ComputeEngineAdapter fully satisfies the ClusterBackend protocol."""
    adapter = vm_environment["adapter"]
    assert isinstance(adapter, ClusterBackend)
    assert hasattr(adapter, "get_cluster_state")
    assert hasattr(adapter, "get_job")
    assert hasattr(adapter, "get_resource")
    assert hasattr(adapter, "start_job")
    assert hasattr(adapter, "pause_job")
    assert hasattr(adapter, "resume_job")
    assert hasattr(adapter, "change_job_priority")
    assert hasattr(adapter, "cancel_job")
    assert hasattr(adapter, "complete_job")
    assert hasattr(adapter, "fail_job")
    assert hasattr(adapter, "get_workload_history")
    assert hasattr(adapter, "current_time")


def test_vm_scheduler_daemon_state_and_yaml_persistence(vm_environment):
    """Verify VMSchedulerDaemon persists and reconciles YAML files on the filesystem."""
    daemon = vm_environment["daemon"]
    state_dir = vm_environment["state_dir"]

    # 1. Add resource
    res = ComputeResource(
        id="node-gpu-h100-1",
        resource_type=ResourceType.GPU_H100_80GB,
        cpu_capacity=32.0,
        memory_capacity_gb=128.0,
        gpu_capacity=2.0,
    )
    daemon.add_resource(res)

    # 2. Add job
    job = daemon.create_job(
        id="job-train-001",
        name="llm-pretrain-batch",
        workload_type=WorkloadType.TRAINING,
        priority=JobPriority.HIGH,
        gpu_required=2.0,
    )
    daemon.submit_job(job.id)

    # Check YAML files exist
    res_yaml = os.path.join(state_dir, "resources.yaml")
    jobs_yaml = os.path.join(state_dir, "jobs.yaml")
    state_yaml = os.path.join(state_dir, "state.yaml")

    assert os.path.exists(res_yaml)
    assert os.path.exists(jobs_yaml)
    assert os.path.exists(state_yaml)

    with open(res_yaml, "r") as f:
        res_data = yaml.safe_load(f)
        assert "node-gpu-h100-1" in res_data
        assert res_data["node-gpu-h100-1"]["gpu_capacity"] == 2.0

    with open(jobs_yaml, "r") as f:
        job_data = yaml.safe_load(f)
        assert "job-train-001" in job_data
        assert job_data["job-train-001"]["priority"] == "HIGH"


def test_compute_engine_adapter_lifecycle_operations(vm_environment):
    """Verify ComputeEngineAdapter CRUD, start, pause, resume, cancel, complete, and fail."""
    adapter = vm_environment["adapter"]

    # 1. Add resource
    res = ComputeResource(
        id="node-gpu-v100-1",
        resource_type=ResourceType.GPU_V100_32GB,
        cpu_capacity=8.0,
        memory_capacity_gb=32.0,
        gpu_capacity=1.0,
    )
    adapter.add_resource(res)
    fetched_res = adapter.get_resource("node-gpu-v100-1")
    assert fetched_res.id == "node-gpu-v100-1"
    assert fetched_res.gpu_capacity == 1.0

    # 2. Create and submit job
    job = adapter.create_job(
        id="job-embed-001",
        name="text-embeddings",
        workload_type=WorkloadType.EMBEDDING,
        priority=JobPriority.MEDIUM,
        gpu_required=1.0,
        estimated_runtime_minutes=45.0,
    )
    assert job.id == "job-embed-001"
    assert job.status in (JobStatus.QUEUED, JobStatus.PENDING)

    # 3. Start job
    started = adapter.start_job(job.id, res.id)
    assert started.status == JobStatus.RUNNING
    assert started.allocated_resource_id == res.id

    # 4. Change priority
    prio_updated = adapter.change_job_priority(job.id, JobPriority.CRITICAL)
    assert prio_updated.priority == JobPriority.CRITICAL

    # 5. Pause job
    paused = adapter.pause_job(job.id)
    assert paused.status == JobStatus.PAUSED
    assert paused.allocated_resource_id is None

    # 6. Resume job
    resumed = adapter.resume_job(job.id, res.id)
    assert resumed.status == JobStatus.RUNNING
    assert resumed.allocated_resource_id == res.id

    # 7. Complete job
    completed = adapter.complete_job(job.id)
    assert completed.status == JobStatus.COMPLETED
    assert completed.allocated_resource_id is None

    # Verify history recorded
    history = adapter.get_workload_history()
    records = history.get_records(job_id=job.id)
    assert len(records) == 1
    assert records[0].status == "COMPLETED"


def test_compute_engine_adapter_error_handling(vm_environment):
    """Verify HTTP error status translation into proper domain exceptions."""
    adapter = vm_environment["adapter"]

    # Not found job
    with pytest.raises(JobNotFoundError):
        adapter.get_job("non-existent-job-id")

    # Not found resource
    with pytest.raises(ResourceNotFoundError):
        adapter.get_resource("non-existent-resource-id")

    # Invalid state transition
    res = adapter.add_resource(
        ComputeResource(
            id="node-gpu-test-1",
            resource_type=ResourceType.GPU_A100_80GB,
            cpu_capacity=16.0,
            memory_capacity_gb=64.0,
            gpu_capacity=1.0,
        )
    )
    job = adapter.create_job(
        id="job-fail-trans-1",
        name="fail-trans",
        workload_type=WorkloadType.TRAINING,
        priority=JobPriority.LOW,
        gpu_required=1.0,
    )
    adapter.start_job(job.id, res.id)

    # Cannot start an already RUNNING job
    with pytest.raises(InvalidStateTransitionError):
        adapter.start_job(job.id, res.id)

    # Cannot resume a RUNNING job
    with pytest.raises(InvalidStateTransitionError):
        adapter.resume_job(job.id)


def test_backend_factory_switching(vm_environment):
    """Verify get_backend instantiates correct backend implementations."""
    app = vm_environment["app"]

    # 1. Explicit simulator
    sim_backend = get_backend("simulator")
    assert sim_backend.__class__.__name__ == "ClusterSimulator"

    # 2. Explicit GCP VM
    vm_backend = get_backend("gcp_vm", app=app)
    assert isinstance(vm_backend, ComputeEngineAdapter)

    # 3. Environment variable switching
    os.environ["WORKLOAD_BACKEND"] = "gcp_vm"
    try:
        env_backend = get_backend(app=app)
        assert isinstance(env_backend, ComputeEngineAdapter)
    finally:
        os.environ.pop("WORKLOAD_BACKEND", None)

    # 4. Invalid backend raises ValueError
    with pytest.raises(ValueError, match="Unknown backend type"):
        get_backend("invalid_unknown_backend")


def test_process_telemetry_reconciliation(vm_environment):
    """Verify daemon tracks subprocess telemetry across start, pause, resume, and completion."""
    adapter = vm_environment["adapter"]

    res = adapter.add_resource(
        ComputeResource(
            id="node-gpu-telemetry-1",
            resource_type=ResourceType.GPU_A100_80GB,
            cpu_capacity=16.0,
            memory_capacity_gb=64.0,
            gpu_capacity=1.0,
        )
    )
    job = adapter.create_job(
        id="job-telem-001",
        name="telemetry-test",
        workload_type=WorkloadType.TRAINING,
        priority=JobPriority.HIGH,
        gpu_required=1.0,
        cpu_required=4.0,
        memory_required_gb=16.0,
        estimated_runtime_minutes=60.0,
    )
    adapter.start_job(job.id, res.id)

    # Inspect live telemetry
    telem = adapter.report_utilization()
    assert "active_processes" in telem
    assert job.id in telem["active_processes"]
    proc = telem["active_processes"][job.id]
    assert proc["status"] == "RUNNING"
    assert proc["cpu_usage_pct"] > 0

    # Pause
    adapter.pause_job(job.id)
    telem_paused = adapter.report_utilization()
    assert telem_paused["active_processes"][job.id]["status"] == "PAUSED"
    assert telem_paused["active_processes"][job.id]["cpu_usage_pct"] == 0.0

    # Resume
    adapter.resume_job(job.id, res.id)
    telem_resumed = adapter.report_utilization()
    assert telem_resumed["active_processes"][job.id]["status"] == "RUNNING"


def test_seamless_agent_preemption_scenario_on_compute_engine(vm_environment):
    """Verify that DeterministicScheduler and AutonomousAgentRunner execute preemption identically on ComputeEngineAdapter."""
    adapter = vm_environment["adapter"]
    scheduler = DeterministicScheduler(backend=adapter)
    storage_repo = InMemoryStorageRepository()

    # 1. Add GPU node to Compute Engine backend
    node = ComputeResource(
        id="node-gpu-a100-vm-1",
        resource_type=ResourceType.GPU_A100_80GB,
        cpu_capacity=16.0,
        memory_capacity_gb=64.0,
        gpu_capacity=1.0,
    )
    adapter.add_resource(node)

    # 2. Running low-priority job
    low_job = adapter.create_job(
        id="job-hparam-vm-001",
        name="hyperparameter-search-vm",
        workload_type=WorkloadType.TRAINING,
        priority=JobPriority.LOW,
        gpu_required=1.0,
        estimated_runtime_minutes=120.0,
    )
    scheduler.start_job(low_job.id, node.id)
    assert adapter.get_job(low_job.id).status == JobStatus.RUNNING

    # 3. Critical job submitted
    crit_job = adapter.create_job(
        id="job-llama-vm-002",
        name="llama3-finetuning-vm",
        workload_type=WorkloadType.FINE_TUNING,
        priority=JobPriority.CRITICAL,
        gpu_required=1.0,
        estimated_runtime_minutes=30.0,
        deadline=datetime.now(timezone.utc) + timedelta(minutes=45),
    )

    # 4. Agent tools wired directly to the ComputeEngineAdapter-backed scheduler
    tools = {t.__name__: t for t in create_scheduler_tools(scheduler, storage_repository=storage_repo)}

    # Agent inspects cluster
    cluster_view = tools["get_cluster_state"]()
    assert "node-gpu-a100-vm-1" in cluster_view["resources"]

    # Preempt low priority job
    pause_res = tools["pause_job"](job_id=low_job.id)
    assert pause_res["success"] is True

    # Start critical job on node
    start_res = tools["start_job"](job_id=crit_job.id, resource_id=node.id)
    assert start_res["success"] is True

    # Verify job and cluster invariants
    job_verif = tools["verify_job"](job_id=crit_job.id)
    assert job_verif["success"] is True

    cluster_verif = scheduler.verify_cluster()
    assert cluster_verif.success is True

    # Check resulting state on VM backend
    assert adapter.get_job(crit_job.id).status == JobStatus.RUNNING
    assert adapter.get_job(low_job.id).status == JobStatus.PAUSED


def test_seamless_workflows_orchestration_on_compute_engine(vm_environment):
    """Verify that Cloud Workflows (LocalWorkflowRunner) executes multi-step reschedule on ComputeEngineAdapter."""
    adapter = vm_environment["adapter"]
    scheduler = DeterministicScheduler(backend=adapter)
    storage_repo = InMemoryStorageRepository()
    workflow_runner = LocalWorkflowRunner(scheduler=scheduler, storage_repository=storage_repo)
    workflow_service = WorkflowService(workflow_adapter=workflow_runner)

    # Setup GPU node and jobs on VM adapter
    gpu_node = adapter.add_resource(
        ComputeResource(
            id="node-gpu-a100-wf",
            resource_type=ResourceType.GPU_A100_80GB,
            cpu_capacity=16.0,
            memory_capacity_gb=64.0,
            gpu_capacity=1.0,
        )
    )

    low_job = adapter.create_job(
        id="job-low-wf-1",
        name="batch-embed-wf",
        workload_type=WorkloadType.EMBEDDING,
        priority=JobPriority.LOW,
        gpu_required=1.0,
    )
    scheduler.start_job(low_job.id, gpu_node.id)
    assert adapter.get_job(low_job.id).status == JobStatus.RUNNING

    crit_job = adapter.create_job(
        id="job-crit-wf-2",
        name="urgent-eval-wf",
        workload_type=WorkloadType.EVALUATION,
        priority=JobPriority.CRITICAL,
        gpu_required=1.0,
    )

    corr_id = "wf-ce-corr-" + str(uuid.uuid4())

    # Run multi_step_reschedule workflow
    result = workflow_service.run_workflow(
        WorkflowName.MULTI_STEP_RESCHEDULE,
        {
            "target_job_id": crit_job.id,
            "target_resource_id": gpu_node.id,
            "preempt_job_id": low_job.id,
            "correlation_id": corr_id,
        },
    )

    assert result.success is True
    assert result.status == "SUCCESS"
    assert len(result.steps) == 7
    assert adapter.get_job(crit_job.id).status == JobStatus.RUNNING
    assert adapter.get_job(low_job.id).status == JobStatus.PAUSED
