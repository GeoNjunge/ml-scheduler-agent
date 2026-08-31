"""Comprehensive tests for Phase 8 Observability Dashboard & Multimodal UX Engine."""

from datetime import datetime, timezone
import pytest
from starlette.testclient import TestClient

from scheduler.dashboard.app import create_dashboard_app
from scheduler.dashboard.state_manager import ActivityItem, ActivityStage, DashboardStateManager
from scheduler.domain.enums import JobPriority, JobStatus, ResourceStatus
from scheduler.storage.in_memory_adapter import InMemoryStorageRepository


@pytest.fixture
def dashboard_manager():
    """Fixture providing an isolated DashboardStateManager."""
    return DashboardStateManager()


@pytest.fixture
def dashboard_client(dashboard_manager):
    """Fixture providing a TestClient configured with isolated DashboardStateManager."""
    app = create_dashboard_app(state_manager=dashboard_manager)
    return TestClient(app)


def test_health_check_endpoint(dashboard_client):
    """Verify GET /health returns service status and version."""
    response = dashboard_client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["service"] == "ml-workload-scheduler-observability"
    assert "version" in data


def test_dashboard_ui_html_rendering(dashboard_client):
    """Verify GET / serves the single-page HTML interface."""
    response = dashboard_client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Autonomous ML Workload Scheduler" in response.text
    assert "Hardware & Accelerator Telemetry" in response.text
    assert "Autonomous Reasoning Chronicle" in response.text


def test_cluster_state_endpoint(dashboard_client):
    """Verify GET /api/v1/cluster/state returns complete hardware allocations, jobs, and summary."""
    response = dashboard_client.get("/api/v1/cluster/state")
    assert response.status_code == 200
    data = response.json()

    assert "overall_utilization" in data
    assert "counts" in data
    assert "resources" in data
    assert "jobs" in data
    assert "summary" in data

    # Verify resource enrichments
    resources = data["resources"]
    assert len(resources) == 3
    node_ids = {r["id"] for r in resources}
    assert "node-gpu-a100-1" in node_ids
    assert "node-gpu-t4-1" in node_ids
    assert "node-cpu-highmem-1" in node_ids

    # Check badge and telemetry enrichments
    for res in resources:
        assert "badge" in res
        assert "telemetry" in res
        assert res["badge"] in ["BUSY", "IDLE", "OFFLINE", "MAINTENANCE"]


def test_resources_and_telemetry_endpoints(dashboard_client):
    """Verify GET /api/v1/resources and GET /api/v1/telemetry return live metric streams."""
    res_resp = dashboard_client.get("/api/v1/resources")
    assert res_resp.status_code == 200
    res_data = res_resp.json()
    assert isinstance(res_data, list)
    assert len(res_data) >= 3

    telem_resp = dashboard_client.get("/api/v1/telemetry")
    assert telem_resp.status_code == 200
    telem_data = telem_resp.json()
    assert "timestamp" in telem_data
    assert "nodes" in telem_data
    assert "jobs" in telem_data
    assert "cluster_gpu_util_pct" in telem_data


def test_jobs_endpoint_and_urgency_indicators(dashboard_client):
    """Verify GET /api/v1/jobs surfaces priority, status, and deadline countdown urgency."""
    response = dashboard_client.get("/api/v1/jobs")
    assert response.status_code == 200
    jobs = response.json()
    assert isinstance(jobs, list)
    assert len(jobs) >= 3

    # Check job-llm-finetune-003 is detected as urgent in initial demo state
    crit_jobs = [j for j in jobs if j["id"] == "job-llm-finetune-003"]
    if crit_jobs:
        crit_job = crit_jobs[0]
        assert crit_job["priority"] == "CRITICAL"
        assert crit_job["status"] == "QUEUED"
        assert crit_job["is_urgent"] is True
        assert crit_job["deadline_in_minutes"] is not None


def test_activity_chronicle_recording_and_filtering(dashboard_client, dashboard_manager):
    """Verify GET /api/v1/events/activity returns timeline records and supports correlation filtering."""
    # Add custom activity
    test_corr_id = "test-corr-trace-12345"
    dashboard_manager.record_activity(
        stage=ActivityStage.GEMINI_REASONING,
        stage_number=4,
        title="Custom Test Activity",
        description="Testing activity chronicle feed filtering",
        correlation_id=test_corr_id,
        status="SUCCESS",
        details={"test_key": "test_val"},
    )

    # 1. Fetch all activities
    resp_all = dashboard_client.get("/api/v1/events/activity")
    assert resp_all.status_code == 200
    all_activities = resp_all.json()
    assert any(item["correlation_id"] == test_corr_id for item in all_activities)

    # 2. Filter by specific correlation_id
    resp_filtered = dashboard_client.get(f"/api/v1/events/activity?correlation_id={test_corr_id}")
    assert resp_filtered.status_code == 200
    filtered = resp_filtered.json()
    assert len(filtered) >= 1
    assert all(item["correlation_id"] == test_corr_id for item in filtered)
    assert filtered[0]["title"] == "Custom Test Activity"


def test_decision_audit_log_and_correlation_filtering(dashboard_client, dashboard_manager):
    """Verify GET /api/v1/decisions retrieves audit records from storage repository."""
    # Seed a decision record
    from scheduler.agent.decision import DecisionRecord
    test_corr_id = "test-corr-decision-6789"
    dec = DecisionRecord(
        correlation_id=test_corr_id,
        triggering_event="TEST_JOB_SUBMITTED",
        selected_action="test_preemption",
        reasoning_summary="Autonomous reasoning test record",
        expected_outcome="Target job runs safely",
        actual_outcome="State verified",
        success=True,
    )
    dashboard_manager.storage_repo.decisions.save_decision(dec)

    # 1. Fetch all decisions
    resp_all = dashboard_client.get("/api/v1/decisions")
    assert resp_all.status_code == 200
    decisions = resp_all.json()
    assert len(decisions) >= 1

    # 2. Filter by correlation ID
    resp_filtered = dashboard_client.get(f"/api/v1/decisions?correlation_id={test_corr_id}")
    assert resp_filtered.status_code == 200
    filtered_decisions = resp_filtered.json()
    assert len(filtered_decisions) == 1
    assert filtered_decisions[0]["correlation_id"] == test_corr_id
    assert filtered_decisions[0]["selected_action"] == "test_preemption"


def test_trigger_critical_job_scenario(dashboard_client):
    """Verify POST /api/v1/scenarios/trigger_critical_job executes preemption workflow & records chronicle."""
    payload = {
        "name": "urgent-llama3-benchmark-run",
        "gpu_required": 1.0,
        "cpu_required": 8.0,
        "memory_required_gb": 64.0,
        "estimated_runtime_minutes": 45.0,
        "deadline_minutes": 45.0,
    }
    response = dashboard_client.post("/api/v1/scenarios/trigger_critical_job", json=payload)
    assert response.status_code == 200
    result = response.json()

    assert result["success"] is True
    assert "job_id" in result
    assert "correlation_id" in result
    assert "decision" in result
    assert result["decision"]["selected_action"] == "preemption"

    # Verify that the chronicle contains all 7 stages for this correlation ID
    corr_id = result["correlation_id"]
    act_resp = dashboard_client.get(f"/api/v1/events/activity?correlation_id={corr_id}")
    assert act_resp.status_code == 200
    activities = act_resp.json()
    stages = {a["stage"] for a in activities}
    assert "EVENT_RECEIVED" in stages
    assert "AGENT_WAKEUP" in stages
    assert "INSPECTING_CLUSTER" in stages
    assert "GEMINI_REASONING" in stages
    assert "WORKFLOW_TRIGGERED" in stages
    assert "ACTION_EXECUTED" in stages
    assert "STATE_VERIFIED" in stages

    # Check updated cluster state shows the critical job running on A100 GPU
    state_resp = dashboard_client.get("/api/v1/cluster/state")
    assert state_resp.status_code == 200
    state = state_resp.json()
    a100_node = [r for r in state["resources"] if r["id"] == "node-gpu-a100-1"][0]
    assert a100_node["current_job_id"] == result["job_id"]


def test_trigger_resource_spike_scenario(dashboard_client):
    """Verify POST /api/v1/scenarios/trigger_resource_spike dispatches telemetry event and logs chronicle."""
    payload = {
        "resource_id": "node-gpu-a100-1",
        "cpu_spike_pct": 99.0,
        "memory_spike_pct": 96.0,
    }
    response = dashboard_client.post("/api/v1/scenarios/trigger_resource_spike", json=payload)
    assert response.status_code == 200
    result = response.json()

    assert result["success"] is True
    assert result["resource_id"] == "node-gpu-a100-1"
    assert "correlation_id" in result


def test_trigger_job_failure_and_recovery_scenario(dashboard_client):
    """Verify POST /api/v1/scenarios/trigger_job_failure activates autonomous failure recovery."""
    payload = {
        "job_id": "job-vision-train-002",
        "failure_reason": "CUDA Out of Memory in gradient backward pass",
    }
    response = dashboard_client.post("/api/v1/scenarios/trigger_job_failure", json=payload)
    assert response.status_code == 200
    result = response.json()

    assert result["success"] is True
    assert result["job_id"] == "job-vision-train-002"
    assert "decision" in result


def test_reset_cluster_state_scenario(dashboard_client):
    """Verify POST /api/v1/scenarios/reset and /api/reset resets state and triggers autonomous evaluation."""
    # First mutate by triggering critical job
    dashboard_client.post("/api/v1/scenarios/trigger_critical_job", json={"name": "temp-crit-job"})

    # Now reset via /api/v1/scenarios/reset
    reset_resp = dashboard_client.post("/api/v1/scenarios/reset")
    assert reset_resp.status_code == 200
    reset_data = reset_resp.json()
    assert reset_data["success"] is True
    assert "correlation_id" in reset_data
    assert reset_data["job_id"] == "job-llm-finetune-003"

    # Confirm activity chronicle has Stage 1 (EVENT_RECEIVED) and Stage 7 (STATE_VERIFIED)
    activity_resp = dashboard_client.get(f"/api/v1/events/activity?correlation_id={reset_data['correlation_id']}")
    assert activity_resp.status_code == 200
    activities = activity_resp.json()
    assert len(activities) >= 6
    stages = [a["stage"] for a in activities]
    assert "EVENT_RECEIVED" in stages
    assert "STATE_VERIFIED" in stages

    # Check Stage 1 event payload details
    stage1 = [a for a in activities if a["stage"] == "EVENT_RECEIVED"][0]
    assert stage1["details"]["job_id"] == "job-llm-finetune-003"
    assert stage1["details"]["priority"] == "CRITICAL"
    assert "timestamp" in stage1["details"]

    # Also test /api/reset route alias
    alias_resp = dashboard_client.post("/api/reset")
    assert alias_resp.status_code == 200
    assert alias_resp.json()["success"] is True


def test_hardware_telemetry_t4_power_and_job_speeds(dashboard_client):
    """Verify T4 GPU power is capped within 45W-65W, A100 is 250W-350W, and jobs have distinct speeds."""
    state_resp = dashboard_client.get("/api/v1/cluster/state")
    assert state_resp.status_code == 200
    state = state_resp.json()

    # Hardware node checks
    resources = {r["id"]: r for r in state["resources"]}
    assert "node-gpu-t4-1" in resources
    assert "node-gpu-a100-1" in resources

    t4_node = resources["node-gpu-t4-1"]
    t4_telem = t4_node["telemetry"]
    # T4 maximum TDP is 70W, operating between 45W and 65W when active
    assert 45.0 <= t4_telem["power_draw_watts"] <= 65.0
    assert t4_node["current_job_id"] == "job-vision-train-002"

    a100_node = resources["node-gpu-a100-1"]
    a100_telem = a100_node["telemetry"]
    assert 250.0 <= a100_telem["power_draw_watts"] <= 350.0

    # Workload throughput speed checks
    jobs = {j["id"]: j for j in state["jobs"]}
    if "job-batch-embed-001" in jobs:
        embed_job = jobs["job-batch-embed-001"]
        assert "docs/sec" in embed_job["telemetry"]["speed_label"]
        assert 1200.0 <= embed_job["telemetry"]["samples_per_sec"] <= 1300.0

    if "job-vision-train-002" in jobs:
        vision_job = jobs["job-vision-train-002"]
        assert "imgs/sec" in vision_job["telemetry"]["speed_label"]
        assert 330.0 <= vision_job["telemetry"]["samples_per_sec"] <= 350.0


def test_dynamic_job_ticker_and_spike_telemetry_sync(dashboard_client, dashboard_manager):
    """Verify live dynamic ticker advances running workloads, pauses hold state, and spikes sync to UI cards."""
    # 1. Test Ticker Progression
    state_before = dashboard_manager.get_cluster_state()
    running_before = {j["id"]: j for j in state_before["jobs"] if j["status"] == "RUNNING"}
    paused_before = {j["id"]: j for j in state_before["jobs"] if j["status"] == "PAUSED"}

    # Tick 4 simulated minutes
    dashboard_manager.tick(delta_seconds=16.0)

    state_after = dashboard_manager.get_cluster_state()
    running_after = {j["id"]: j for j in state_after["jobs"] if j["status"] == "RUNNING"}
    paused_after = {j["id"]: j for j in state_after["jobs"] if j["status"] == "PAUSED"}

    for jid, j_b in running_before.items():
        j_a = running_after[jid]
        assert j_a["elapsed_runtime_minutes"] > j_b["elapsed_runtime_minutes"]
        assert j_a["progress_pct"] >= j_b["progress_pct"]

    for jid, j_b in paused_before.items():
        j_a = paused_after[jid]
        assert j_a["elapsed_runtime_minutes"] == j_b["elapsed_runtime_minutes"]
        assert j_a["progress_pct"] == j_b["progress_pct"]

    # 2. Test Resource Spike Binding
    spike_resp = dashboard_client.post(
        "/api/v1/scenarios/trigger_resource_spike",
        json={"resource_id": "node-gpu-a100-1", "cpu_spike_pct": 98.0, "memory_spike_pct": 95.0},
    )
    assert spike_resp.status_code == 200
    state_spiked = dashboard_client.get("/api/v1/cluster/state").json()
    resources_spiked = {r["id"]: r for r in state_spiked["resources"]}
    a100_spiked = resources_spiked["node-gpu-a100-1"]

    assert a100_spiked["badge"] == "SPIKE"
    assert a100_spiked["allocated_cpu"] == 15.7
    assert a100_spiked["allocated_memory_gb"] == 121.6
    assert a100_spiked["cpu_utilization"] == 98.0
    assert a100_spiked["memory_utilization"] == 95.0
    assert a100_spiked["telemetry"]["is_spike"] is True
    assert a100_spiked["telemetry"]["power_draw_watts"] >= 340.0
    assert a100_spiked["telemetry"]["temperature_celsius"] >= 80.0

    # 3. Test Normalization on Reset
    dashboard_client.post("/api/reset")
    state_reset = dashboard_client.get("/api/v1/cluster/state").json()
    resources_reset = {r["id"]: r for r in state_reset["resources"]}
    assert resources_reset["node-gpu-a100-1"]["badge"] != "SPIKE"


def test_sse_stream_route_aliases(dashboard_manager):
    """Verify all SSE stream route aliases are properly registered in the FastAPI app."""
    app = create_dashboard_app(state_manager=dashboard_manager)
    registered_paths = [route.path for route in app.routes]

    for alias in [
        "/api/v1/stream/events",
        "/api/v1/events/stream",
        "/events/stream",
        "/api/reset",
        "/api/v1/reset",
        "/api/v1/telemetry/stream-reasoning",
        "/api/telemetry/stream-reasoning",
        "/telemetry/stream-reasoning",
        "/api/v1/stream/reasoning",
    ]:
        assert alias in registered_paths


def test_reasoning_stream_subscription_and_emission(dashboard_manager):
    """Verify reasoning event listeners receive fine-grained candidate evaluations and decision events."""
    received = []

    def on_event(payload):
        received.append(payload)

    dashboard_manager.subscribe_reasoning(on_event)
    dashboard_manager.emit_reasoning_event(
        "candidate_evaluation",
        {
            "node_id": "node-gpu-t4-1",
            "node_type": "GPU_T4_16GB",
            "constraint_violations": ["VRAM: 0.0 GB available < 80.0 GB required (-80.0 GB deficit)"],
            "thought_narrative": "Rejected candidate: Node 16GB VRAM insufficient for 80GB workload.",
        },
        correlation_id="corr-test-123",
    )

    assert len(received) == 1
    assert received[0]["event_type"] == "candidate_evaluation"
    assert received[0]["correlation_id"] == "corr-test-123"
    assert received[0]["data"]["node_id"] == "node-gpu-t4-1"
    assert "VRAM: 0.0 GB available < 80.0 GB required (-80.0 GB deficit)" in received[0]["data"]["constraint_violations"]


    dashboard_manager.unsubscribe_reasoning(on_event)
    dashboard_manager.emit_reasoning_event("observation", {"msg": "Cluster state changed"})
    assert len(received) == 1  # No new events received after unsubscribing



def test_critical_job_submission_emits_reasoning_and_negative_constraints(dashboard_client):
    """Verify submitting a critical job evaluates preemption and records hardware_constraint_analysis."""
    # Reset cluster to deterministic baseline
    reset_resp = dashboard_client.post("/api/reset")
    assert reset_resp.status_code == 200

    # Submit critical job
    crit_resp = dashboard_client.post(
        "/api/v1/scenarios/trigger_critical_job",
        json={"name": "urgent-llama3-finetune", "deadline_minutes": 30.0, "gpu_required": 1.0},
    )
    assert crit_resp.status_code == 200
    res_data = crit_resp.json()
    assert "correlation_id" in res_data
    assert "decision" in res_data
    assert res_data["decision"]["selected_action"] in ["preempt", "preemption", "wait", "allocate"]

    # Retrieve decision records
    dec_resp = dashboard_client.get(f"/api/v1/decisions?correlation_id={res_data['correlation_id']}")
    assert dec_resp.status_code == 200
    decisions = dec_resp.json()
    assert len(decisions) >= 1

    latest_dec = decisions[0]
    assert "hardware_constraint_analysis" in latest_dec
    assert isinstance(latest_dec["hardware_constraint_analysis"], list)


def test_dashboard_ui_fallback_when_file_missing(monkeypatch, dashboard_manager):
    """Verify GET / returns fallback HTML string when index.html cannot be located."""
    from pathlib import Path

    app = create_dashboard_app(state_manager=dashboard_manager)
    client = TestClient(app)

    orig_is_file = Path.is_file

    def mock_is_file(self):
        if "index.html" in str(self):
            return False
        return orig_is_file(self)

    monkeypatch.setattr(Path, "is_file", mock_is_file)
    response = client.get("/")
    assert response.status_code == 200
    assert "Autonomous ML Scheduler Dashboard" in response.text
    assert "UI loading..." in response.text


def test_compute_device_terminal_logs_and_reset(dashboard_client):
    """Verify simulated device terminal logs for A100, T4, and CPU nodes, plus preemption transitions."""
    from scheduler.demo.mock_terminal_logs import mock_terminal_logs

    # 1. Reset to initial baseline state (Step 0)
    mock_terminal_logs.reset()

    # 2. Check initial A100 logs (Step 0)
    a100_resp = dashboard_client.get("/api/v1/nodes/node-gpu-a100-1/logs")
    assert a100_resp.status_code == 200
    a100_data = a100_resp.json()
    assert a100_data["node_id"] == "node-gpu-a100-1"
    logs_a100 = a100_data["logs"]
    assert any("NVIDIA-SMI" in line for line in logs_a100)
    assert any("job-batch-embed-001" in line for line in logs_a100)
    assert not any("SIGTSTP" in line for line in logs_a100)

    # Check raw text endpoint alias
    a100_raw = dashboard_client.get("/api/v1/nodes/node-gpu-a100-1/raw_logs")
    assert a100_raw.status_code == 200
    assert "NVIDIA A100-SXM4-80GB" in a100_raw.text

    # 3. Check T4 logs
    t4_resp = dashboard_client.get("/api/nodes/node-gpu-t4-1/logs")
    assert t4_resp.status_code == 200
    t4_data = t4_resp.json()
    logs_t4 = t4_data["logs"]
    assert any("Tesla T4" in line for line in logs_t4)
    assert any("job-vision-train-002" in line for line in logs_t4)
    assert any("338 imgs/sec" in line for line in logs_t4)

    # 4. Check HighMem CPU logs
    cpu_resp = dashboard_client.get("/api/v1/nodes/node-cpu-highmem-1/logs")
    assert cpu_resp.status_code == 200
    cpu_data = cpu_resp.json()
    logs_cpu = cpu_data["logs"]
    assert any("256.0 GB" in line for line in logs_cpu)
    assert any("No discrete GPU accelerators detected" in line for line in logs_cpu)

    # 5. Transition to Preemption state (Step 3)
    mock_terminal_logs.set_preemption_state(True)

    # 6. Check A100 logs now contain preemption signals and LoRA training
    a100_post_resp = dashboard_client.get("/api/v1/nodes/node-gpu-a100-1/logs")
    assert a100_post_resp.status_code == 200
    logs_a100_post = a100_post_resp.json()["logs"]
    assert any("SIGTSTP" in line for line in logs_a100_post)
    assert any("SIGCONT" in line for line in logs_a100_post)
    assert any("2,438 tokens/sec" in line for line in logs_a100_post)
    assert any("Loss: 2.1055" in line for line in logs_a100_post)

    # 7. Reset and confirm logs return to Step 0
    mock_terminal_logs.reset()
    a100_reset_resp = dashboard_client.get("/api/v1/nodes/node-gpu-a100-1/logs")
    assert a100_reset_resp.status_code == 200
    assert not any("SIGTSTP" in line for line in a100_reset_resp.json()["logs"])





