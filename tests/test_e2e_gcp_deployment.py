"""Comprehensive End-to-End Tests for Phase 9 GCP Production Infrastructure & Cloud Run Deployment."""

import os
from pathlib import Path
import pytest
from starlette.testclient import TestClient

from scheduler.config import ProductionConfig, check_subsystem_health, get_config
from scheduler.control_plane.scheduler import DeterministicScheduler
from scheduler.dashboard.app import create_dashboard_app
from scheduler.dashboard.state_manager import DashboardStateManager
from scheduler.demo.demo_data import create_demo_cluster
from scheduler.domain.enums import JobPriority, JobStatus
from scheduler.storage.in_memory_adapter import InMemoryStorageRepository


def test_production_config_defaults_and_redaction(monkeypatch):
    """Verify ProductionConfig parses environment variables and redacts secrets properly."""
    monkeypatch.setenv("GCP_PROJECT_ID", "hackathon-ml-prod")
    monkeypatch.setenv("GCP_REGION", "us-east4")
    monkeypatch.setenv("PUBSUB_TOPIC_ID", "prod-ml-events")
    monkeypatch.setenv("WORKLOAD_BACKEND", "gcp_vm")
    monkeypatch.setenv("GCP_VM_AUTH_TOKEN", "super-secret-token-12345")
    monkeypatch.setenv("GEMINI_API_KEY", "ai-secret-key-999")

    cfg = get_config()
    assert cfg.project_id == "hackathon-ml-prod"
    assert cfg.region == "us-east4"
    assert cfg.pubsub_topic_id == "prod-ml-events"
    assert cfg.workload_backend == "gcp_vm"
    assert cfg.vm_auth_token == "super-secret-token-12345"
    assert cfg.gemini_api_key == "ai-secret-key-999"

    # Verify secret redaction for logging/audit
    dump = cfg.to_dict(redact_secrets=True)
    assert dump["vm_auth_token"] == "***REDACTED***"
    assert dump["gemini_api_key"] == "***REDACTED***"
    assert dump["project_id"] == "hackathon-ml-prod"


def test_subsystem_health_diagnostics():
    """Verify subsystem diagnostic health check across components."""
    sim = create_demo_cluster()
    storage = InMemoryStorageRepository()

    # 1. Healthy state
    diag_healthy = check_subsystem_health(backend=sim, storage=storage)
    assert diag_healthy["status"] == "healthy"
    assert diag_healthy["components"]["backend"] == "healthy"
    assert diag_healthy["components"]["storage"] == "healthy"
    assert diag_healthy["details"]["backend_nodes_count"] == 3

    # 2. Degraded backend simulation
    class BrokenBackend:
        def inspect_cluster(self):
            raise ConnectionError("GCP VM target unreachable")

    diag_degraded = check_subsystem_health(backend=BrokenBackend(), storage=storage)
    assert diag_degraded["status"] == "degraded"
    assert "degraded" in diag_degraded["components"]["backend"]


def test_cloud_run_fastapi_production_startup_and_health():
    """Verify Cloud Run FastAPI application starts up cleanly with deep health diagnostics."""
    manager = DashboardStateManager()
    app = create_dashboard_app(state_manager=manager)
    client = TestClient(app)

    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["service"] == "ml-workload-scheduler-observability"
    assert "components" in data
    assert data["components"]["control_plane"] == "healthy"
    assert data["components"]["backend"] == "healthy"


def test_end_to_end_cloud_run_pipeline_execution():
    """Verify full end-to-end execution pipeline simulating a production Cloud Run environment.

    Pipeline path:
    [API Call] -> [Pub/Sub Event] -> [Idempotent Processor] -> [ADK Agent + Gemini Reasoning]
    -> [Cloud Workflows Preemption] -> [Deterministic Scheduler Verification]
    -> [Firestore Audit Memory] -> [Observability Chronicle]
    """
    manager = DashboardStateManager()
    app = create_dashboard_app(state_manager=manager)
    client = TestClient(app)

    # 1. Inspect initial cluster state
    init_resp = client.get("/api/v1/cluster/state")
    assert init_resp.status_code == 200
    init_state = init_resp.json()
    assert init_state["counts"]["running"] == 2
    assert init_state["counts"]["queued"] == 2

    # 2. Trigger critical job submission scenario
    crit_payload = {
        "name": "urgent-gcp-llama3-benchmark",
        "gpu_required": 1.0,
        "cpu_required": 8.0,
        "memory_required_gb": 64.0,
        "estimated_runtime_minutes": 45.0,
        "deadline_minutes": 60.0,
    }
    trigger_resp = client.post("/api/v1/scenarios/trigger_critical_job", json=crit_payload)
    assert trigger_resp.status_code == 200
    trigger_data = trigger_resp.json()

    assert trigger_data["success"] is True
    assert "job_id" in trigger_data
    assert "correlation_id" in trigger_data
    corr_id = trigger_data["correlation_id"]
    job_id = trigger_data["job_id"]

    # 3. Verify that 7-step chronicle tracked the entire flow
    act_resp = client.get(f"/api/v1/events/activity?correlation_id={corr_id}")
    assert act_resp.status_code == 200
    activities = act_resp.json()
    assert len(activities) >= 6
    stages = [a["stage"] for a in activities]
    assert "EVENT_RECEIVED" in stages
    assert "AGENT_WAKEUP" in stages
    assert "INSPECTING_CLUSTER" in stages
    assert "GEMINI_REASONING" in stages
    assert "WORKFLOW_TRIGGERED" in stages
    assert "ACTION_EXECUTED" in stages
    assert "STATE_VERIFIED" in stages

    # 4. Verify decision audit memory persisted in storage repository
    dec_resp = client.get(f"/api/v1/decisions?correlation_id={corr_id}")
    assert dec_resp.status_code == 200
    decisions = dec_resp.json()
    assert len(decisions) == 1
    decision = decisions[0]
    assert decision["correlation_id"] == corr_id
    assert decision["selected_action"] == "preemption"
    assert decision["success"] is True
    assert "Gemini" in decision["reasoning_summary"] or "preempting" in decision["reasoning_summary"]

    # 5. Verify post-action state integrity on the cluster
    post_resp = client.get("/api/v1/cluster/state")
    assert post_resp.status_code == 200
    post_state = post_resp.json()
    # The critical job must be running on the A100 GPU
    a100_node = next(r for r in post_state["resources"] if r["id"] == "node-gpu-a100-1")
    assert a100_node["current_job_id"] == job_id


def test_iac_and_deployment_files_exist_and_valid():
    """Verify presence and non-empty status of all GCP deployment and IaC assets."""
    root = Path(__file__).parent.parent

    # Docker & Compose
    assert (root / "Dockerfile").is_file()
    assert (root / "docker-compose.yml").is_file()
    assert (root / ".dockerignore").is_file()

    # Scripts
    assert (root / "scripts" / "deploy.sh").is_file()
    assert (root / "scripts" / "vm_startup.sh").is_file()

    # Terraform
    assert (root / "terraform" / "main.tf").is_file()
    assert (root / "terraform" / "variables.tf").is_file()
    assert (root / "terraform" / "outputs.tf").is_file()

    # Verify content keywords in deploy.sh
    deploy_sh = (root / "scripts" / "deploy.sh").read_text()
    assert "gcloud run deploy" in deploy_sh
    assert "roles/datastore.user" in deploy_sh
    assert "roles/pubsub.editor" in deploy_sh
    assert "roles/workflows.invoker" in deploy_sh

    # Verify Terraform manifests
    main_tf = (root / "terraform" / "main.tf").read_text()
    assert "google_cloud_run_v2_service" in main_tf
    assert "google_pubsub_topic" in main_tf
    assert "google_firestore_database" in main_tf
    assert "google_workflows_workflow" in main_tf
