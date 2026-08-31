"""Comprehensive Unit and Integration Tests for the Dynamic Compute Management System.

Tests:
1. BaseComputeAdapter interface
2. SimulatedComputeAdapter resource consumption, latency, and lifecycle
3. GCPComputeAdapter live/REST VM daemon communication & instance control
4. ComputeRegistry dynamic node registration, routing, and hierarchical mode toggling
5. DeterministicScheduler integration with ComputeRegistry
6. Dashboard REST API endpoints (POST/GET /api/compute/nodes, PUT /api/compute/mode)
7. CLI compute_control command parsing and invocation
8. Agent tools for dynamic compute management
"""

from __future__ import annotations

from datetime import datetime, timezone
import pytest
from starlette.testclient import TestClient

from scheduler.agent.tools import create_scheduler_tools
from scheduler.cli.compute_control import build_parser
from scheduler.compute_engine.adapters import (
    BaseComputeAdapter,
    GCPComputeAdapter,
    SimulatedComputeAdapter,
)
from scheduler.compute_engine.daemon import create_vm_app
from scheduler.compute_engine.registry import ComputeNodeSpec, ComputeRegistry
from scheduler.control_plane.factory import get_backend
from scheduler.control_plane.scheduler import DeterministicScheduler
from scheduler.dashboard.app import create_dashboard_app
from scheduler.dashboard.state_manager import DashboardStateManager
from scheduler.domain.enums import (
    ExecutionMode,
    JobPriority,
    JobStatus,
    ProviderType,
    ResourceStatus,
    ResourceType,
    WorkloadType,
)
from scheduler.domain.exceptions import (
    JobNotFoundError,
    ResourceCapacityError,
    ResourceNotFoundError,
    ResourceUnavailableError,
)
from scheduler.domain.job import Job
from scheduler.domain.resource import ComputeResource


# -----------------------------------------------------------------------------
# 1. SimulatedComputeAdapter Unit Tests
# -----------------------------------------------------------------------------

def test_simulated_compute_adapter_lifecycle():
    """Verify SimulatedComputeAdapter allocation, execution, status, pause, resume, and release."""
    adapter = SimulatedComputeAdapter(latency_ms=0.0)
    node = ComputeResource(
        id="sim-node-1",
        resource_type=ResourceType.GPU_A100_80GB,
        cpu_capacity=16.0,
        memory_capacity_gb=64.0,
        gpu_capacity=1.0,
        provider_type=ProviderType.SIMULATED,
        execution_mode=ExecutionMode.SIMULATED,
    )
    job = Job(
        id="sim-job-1",
        name="test-sim-workload",
        workload_type=WorkloadType.FINE_TUNING,
        priority=JobPriority.HIGH,
        cpu_required=4.0,
        memory_required_gb=16.0,
        gpu_required=1.0,
    )

    # 1. Allocate
    alloc_res = adapter.allocate_node(node=node, job=job)
    assert alloc_res["status"] == "ALLOCATED"
    assert alloc_res["provider_type"] == "SIMULATED"
    assert node.status == ResourceStatus.BUSY
    assert node.current_job_id == "sim-job-1"

    # 2. Execute
    exec_res = adapter.execute_workload(job_id=job.id, node_id=node.id, job=job, node=node)
    assert exec_res["status"] == "RUNNING"
    assert "telemetry" in exec_res

    # 3. Status
    status_res = adapter.get_node_status(node_id=node.id, node=node)
    assert status_res["status"] == "BUSY"
    assert status_res["current_job_id"] == "sim-job-1"

    # 4. Pause
    pause_res = adapter.pause_workload(job_id=job.id, node_id=node.id, job=job, node=node)
    assert pause_res["status"] == "PAUSED"
    assert node.status == ResourceStatus.IDLE

    # 5. Resume
    resume_res = adapter.resume_workload(job_id=job.id, node_id=node.id, job=job, node=node)
    assert resume_res["status"] == "RUNNING"
    assert node.status == ResourceStatus.BUSY

    # 6. Release
    rel_res = adapter.release_node(node_id=node.id, job_id=job.id, node=node)
    assert rel_res["status"] == "RELEASED"
    assert node.status == ResourceStatus.IDLE
    assert node.current_job_id is None


def test_simulated_compute_adapter_capacity_constraints():
    """Verify SimulatedComputeAdapter enforces CPU, Memory, and GPU limits."""
    adapter = SimulatedComputeAdapter()
    node = ComputeResource(
        id="small-node",
        resource_type=ResourceType.CPU_STANDARD,
        cpu_capacity=2.0,
        memory_capacity_gb=4.0,
        gpu_capacity=0.0,
    )

    # Excessive CPU
    huge_cpu_job = Job(id="j-huge-cpu", name="j1", workload_type=WorkloadType.TRAINING, cpu_required=8.0, memory_required_gb=2.0)
    with pytest.raises(ResourceCapacityError):
        adapter.allocate_node(node=node, job=huge_cpu_job)

    # Excessive GPU
    gpu_job = Job(id="j-gpu", name="j2", workload_type=WorkloadType.TRAINING, cpu_required=1.0, memory_required_gb=2.0, gpu_required=1.0)
    with pytest.raises(ResourceCapacityError):
        adapter.allocate_node(node=node, job=gpu_job)


# -----------------------------------------------------------------------------
# 2. GCPComputeAdapter Unit & Live Daemon Tests
# -----------------------------------------------------------------------------

def test_gcp_compute_adapter_with_vm_app():
    """Verify GCPComputeAdapter communicating with FastAPI VM daemon TestClient."""
    vm_app = create_vm_app()
    adapter = GCPComputeAdapter(app=vm_app, project_id="test-proj", zone="us-central1-a")

    node = ComputeResource(
        id="vm-node-1",
        resource_type=ResourceType.GPU_A100_80GB,
        cpu_capacity=16.0,
        memory_capacity_gb=64.0,
        gpu_capacity=1.0,
        provider_type=ProviderType.GCP,
        execution_mode=ExecutionMode.REAL_GCP,
    )
    job = Job(
        id="gcp-job-1",
        name="gcp-training",
        workload_type=WorkloadType.TRAINING,
        priority=JobPriority.HIGH,
        cpu_required=4.0,
        memory_required_gb=16.0,
        gpu_required=1.0,
    )

    # Allocate
    alloc_res = adapter.allocate_node(node=node, job=job)
    assert alloc_res["provider_type"] == "GCP"
    assert alloc_res["execution_mode"] == "REAL_GCP"

    # Execute / Start
    exec_res = adapter.execute_workload(job_id=job.id, node_id=node.id, job=job, node=node)
    assert exec_res["status"] == "RUNNING"
    assert exec_res["provider_type"] == "GCP"

    # Status
    status_res = adapter.get_node_status(node_id=node.id, node=node)
    assert status_res["provider_type"] == "GCP"

    # VM Instance control helpers
    start_vm = adapter.start_vm_instance("vm-instance-1")
    assert start_vm["status"] == "STARTING"
    assert start_vm["project_id"] == "test-proj"

    stop_vm = adapter.stop_vm_instance("vm-instance-1")
    assert stop_vm["status"] == "STOPPING"

    adapter.close()


def test_gcp_compute_adapter_fallback_resilience():
    """Verify GCPComputeAdapter falls back cleanly when target VM host is offline."""
    # Point to nonexistent port
    adapter = GCPComputeAdapter(base_url="http://127.0.0.1:59999", timeout=0.2)
    node = ComputeResource(
        id="fallback-node",
        resource_type=ResourceType.GPU_T4_16GB,
        cpu_capacity=8.0,
        memory_capacity_gb=32.0,
        gpu_capacity=1.0,
    )
    job = Job(id="j-fallback", name="fallback-workload", workload_type=WorkloadType.TRAINING, cpu_required=2.0, memory_required_gb=4.0, gpu_required=1.0)

    exec_res = adapter.execute_workload(job_id=job.id, node_id=node.id, job=job, node=node)
    assert exec_res["status"] == "RUNNING"
    assert exec_res["provider_type"] == "GCP"
    assert exec_res.get("fallback") is True
    adapter.close()


# -----------------------------------------------------------------------------
# 3. Dynamic ComputeRegistry & Hierarchical Execution Mode Tests
# -----------------------------------------------------------------------------

def test_compute_registry_dynamic_node_registration():
    """Verify registering, querying, unregistering, and updating dynamic compute node specs."""
    registry = ComputeRegistry()

    # 1. Register via ComputeNodeSpec
    spec = ComputeNodeSpec(
        node_id="custom-h100-node",
        gpu_type="GPU_A100_80GB",
        vram_gb=80.0,
        cpu_cores=32.0,
        memory_gb=128.0,
        provider_type="GCP",
    )
    node = registry.register_node(spec)
    assert node.id == "custom-h100-node"
    assert node.cpu_capacity == 32.0
    assert node.memory_capacity_gb == 128.0
    assert node.vram_gb == 80.0
    assert node.provider_type == ProviderType.GCP

    # 2. Register via dict
    dict_node = registry.register_node({
        "node_id": "dict-cpu-node",
        "gpu_type": "CPU_STANDARD",
        "cpu_cores": 8.0,
        "memory_gb": 32.0,
        "provider_type": "SIMULATED",
    })
    assert dict_node.id == "dict-cpu-node"
    assert len(registry.list_nodes()) == 2

    # 3. Retrieve
    retrieved = registry.get_node("custom-h100-node")
    assert retrieved.id == "custom-h100-node"

    # 4. Unregister
    assert registry.unregister_node("dict-cpu-node") is True
    assert len(registry.list_nodes()) == 1

    with pytest.raises(ResourceNotFoundError):
        registry.get_node("dict-cpu-node")


def test_compute_registry_hierarchical_mode_toggle():
    """Verify global execution mode vs per-node override routing."""
    sim_adapter = SimulatedComputeAdapter()
    vm_app = create_vm_app()
    gcp_adapter = GCPComputeAdapter(app=vm_app)

    registry = ComputeRegistry(
        global_execution_mode=ExecutionMode.SIMULATED,
        simulated_adapter=sim_adapter,
        gcp_adapter=gcp_adapter,
    )

    # Register Node 1 (Default: inherits global mode = SIMULATED)
    node1 = registry.register_node(
        ComputeNodeSpec(node_id="node-sim", gpu_type="GPU_T4_16GB", vram_gb=16.0, cpu_cores=8.0, memory_gb=32.0)
    )
    assert registry.get_adapter_for_node(node1) is sim_adapter

    # Register Node 2 with explicit GCP override
    node2 = registry.register_node(
        ComputeNodeSpec(
            node_id="node-gcp-override",
            gpu_type="GPU_A100_80GB",
            vram_gb=80.0,
            cpu_cores=16.0,
            memory_gb=64.0,
            provider_type="GCP",
            execution_mode="REAL_GCP",
        )
    )
    assert registry.get_adapter_for_node(node2) is gcp_adapter

    # Toggle global mode to REAL_GCP
    registry.set_execution_mode("REAL_GCP")
    assert registry.get_adapter_for_node(node1) is gcp_adapter
    assert registry.get_adapter_for_node(node2) is gcp_adapter

    # Toggle node1 back to SIMULATED specifically
    registry.set_execution_mode("SIMULATED", node_id="node-sim")
    assert registry.get_adapter_for_node("node-sim") is sim_adapter
    assert registry.get_adapter_for_node("node-gcp-override") is gcp_adapter


# -----------------------------------------------------------------------------
# 4. DeterministicScheduler Integration with ComputeRegistry Backend
# -----------------------------------------------------------------------------

def test_deterministic_scheduler_with_compute_registry():
    """Verify DeterministicScheduler operating on ComputeRegistry as ClusterBackend."""
    registry = ComputeRegistry()
    registry.register_node(
        ComputeNodeSpec(node_id="reg-gpu-1", gpu_type="GPU_A100_80GB", vram_gb=80.0, cpu_cores=16.0, memory_gb=64.0)
    )
    scheduler = DeterministicScheduler(backend=registry)

    # Create job in registry
    job = registry.create_job(
        id="reg-job-1",
        name="Lora-FineTune",
        workload_type=WorkloadType.FINE_TUNING,
        priority=JobPriority.HIGH,
        cpu_required=4.0,
        memory_required_gb=16.0,
        gpu_required=1.0,
    )
    registry.submit_job(job)

    # Start job via scheduler
    res = scheduler.start_job(job_id=job.id, resource_id="reg-gpu-1")
    assert res.success
    assert res.action == "start_job"

    # Inspect cluster state
    state = scheduler.inspect_cluster()
    assert state.jobs["reg-job-1"].status == JobStatus.RUNNING
    assert state.resources["reg-gpu-1"].status == ResourceStatus.BUSY

    # Pause job
    pause_res = scheduler.pause_job("reg-job-1")
    assert pause_res.success
    assert scheduler.inspect_cluster().jobs["reg-job-1"].status == JobStatus.PAUSED
    assert scheduler.inspect_cluster().resources["reg-gpu-1"].status == ResourceStatus.IDLE

    # Resume job
    resume_res = scheduler.resume_job("reg-job-1", resource_id="reg-gpu-1")
    assert resume_res.success
    assert scheduler.inspect_cluster().jobs["reg-job-1"].status == JobStatus.RUNNING



def test_factory_get_backend_registry():
    """Verify get_backend('registry') returns ComputeRegistry instance."""
    backend = get_backend("registry")
    assert isinstance(backend, ComputeRegistry)


# -----------------------------------------------------------------------------
# 5. Dashboard REST API Endpoints Tests
# -----------------------------------------------------------------------------

def test_dashboard_api_dynamic_compute_endpoints():
    """Verify POST /api/compute/nodes, GET /api/compute/nodes, and PUT /api/compute/mode."""
    state_mgr = DashboardStateManager()
    app = create_dashboard_app(state_manager=state_mgr)
    client = TestClient(app)

    # 1. GET /api/compute/nodes
    get_res = client.get("/api/compute/nodes")
    assert get_res.status_code == 200
    nodes = get_res.json()
    assert isinstance(nodes, list)
    initial_count = len(nodes)

    # 2. POST /api/compute/nodes
    post_payload = {
        "node_id": "api-gpu-h100",
        "gpu_type": "GPU_A100_80GB",
        "vram_gb": 80.0,
        "cpu_cores": 32.0,
        "memory_gb": 128.0,
        "status": "IDLE",
        "provider_type": "SIMULATED",
    }
    post_res = client.post("/api/compute/nodes", json=post_payload)
    assert post_res.status_code == 200
    created_node = post_res.json()
    assert created_node["id"] == "api-gpu-h100"
    assert created_node["cpu_capacity"] == 32.0

    # Verify count incremented
    get_res2 = client.get("/api/compute/nodes")
    assert len(get_res2.json()) == initial_count + 1

    # 3. PUT /api/compute/mode (Global)
    put_res = client.put("/api/compute/mode", json={"execution_mode": "REAL_GCP"})
    assert put_res.status_code == 200
    mode_data = put_res.json()
    assert mode_data["execution_mode"] == "REAL_GCP"
    assert mode_data["scope"] == "global"

    # 4. PUT /api/compute/mode (Per-node)
    put_node_res = client.put("/api/compute/mode", json={"mode": "SIMULATED", "node_id": "api-gpu-h100"})
    assert put_node_res.status_code == 200
    node_mode_data = put_node_res.json()
    assert node_mode_data["execution_mode"] == "SIMULATED"
    assert node_mode_data["node_id"] == "api-gpu-h100"


# -----------------------------------------------------------------------------
# 6. CLI Compute Control Tests
# -----------------------------------------------------------------------------

def test_cli_compute_control_parser():
    """Verify CLI parser options for list, register, and set-mode subcommands."""
    parser = build_parser()

    # list
    args_list = parser.parse_args(["list", "--server-url", "http://127.0.0.1:8000"])
    assert args_list.subcommand == "list"
    assert args_list.server_url == "http://127.0.0.1:8000"

    # register
    args_reg = parser.parse_args([
        "register",
        "--node-id", "cli-node-1",
        "--gpu-type", "GPU_A100_80GB",
        "--vram-gb", "80",
        "--cpu-cores", "16",
        "--memory-gb", "64",
        "--provider-type", "GCP",
    ])
    assert args_reg.subcommand == "register"
    assert args_reg.node_id == "cli-node-1"
    assert args_reg.vram_gb == 80.0
    assert args_reg.provider_type == "GCP"

    # set-mode
    args_mode = parser.parse_args(["set-mode", "--mode", "REAL_GCP", "--node-id", "cli-node-1"])
    assert args_mode.subcommand == "set-mode"
    assert args_mode.mode == "REAL_GCP"
    assert args_mode.node_id == "cli-node-1"


# -----------------------------------------------------------------------------
# 7. Agent Tools Dynamic Compute Integration Tests
# -----------------------------------------------------------------------------

def test_agent_tools_dynamic_compute():
    """Verify dynamic compute tools bound to Google ADK scheduler tools."""
    registry = ComputeRegistry()
    scheduler = DeterministicScheduler(backend=registry)
    tool_list = create_scheduler_tools(scheduler)
    tools = {t.__name__: t for t in tool_list}

    # Register node via tool
    res = tools["register_compute_node"](
        node_id="tool-node-a100",
        gpu_type="GPU_A100_80GB",
        vram_gb=80.0,
        cpu_cores=16.0,
        memory_gb=64.0,
        provider_type="SIMULATED",
    )
    assert res["id"] == "tool-node-a100"

    # List nodes via tool
    nodes = tools["list_compute_nodes"]()
    assert len(nodes) == 1
    assert nodes[0]["id"] == "tool-node-a100"

    # Toggle mode via tool
    toggle_res = tools["toggle_compute_mode"](execution_mode="REAL_GCP", node_id="tool-node-a100")
    assert toggle_res["execution_mode"] == "REAL_GCP"
