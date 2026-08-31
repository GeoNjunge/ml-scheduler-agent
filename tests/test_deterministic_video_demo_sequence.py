from __future__ import annotations

import os
from starlette.testclient import TestClient

from scheduler.dashboard.app import create_dashboard_app
from scheduler.dashboard.state_manager import DashboardStateManager
from scheduler.demo.mock_terminal_logs import mock_terminal_logs


def test_complete_deterministic_video_demo_sequence(monkeypatch):
    """End-to-end verification of the 4-step deterministic video demo sequence under WORKLOAD_BACKEND=local."""
    monkeypatch.setenv("WORKLOAD_BACKEND", "local")

    manager = DashboardStateManager()
    app = create_dashboard_app(state_manager=manager)
    client = TestClient(app)

    # --------------------------------------------------------------------------
    # Step 0: Initial State Verification
    # --------------------------------------------------------------------------
    mock_terminal_logs.reset()

    state_resp = client.get("/api/v1/cluster/state")
    assert state_resp.status_code == 200
    state = state_resp.json()

    res_map = {r["id"]: r for r in state["resources"]}
    assert "node-gpu-a100-1" in res_map
    assert "node-gpu-t4-1" in res_map
    assert "node-cpu-highmem-1" in res_map

    a100 = res_map["node-gpu-a100-1"]
    t4 = res_map["node-gpu-t4-1"]
    cpu = res_map["node-cpu-highmem-1"]

    assert a100["status"] == "BUSY"
    assert a100["current_job_id"] == "job-batch-embed-001"
    assert a100["allocated_gpu"] == 1.0

    assert t4["status"] == "BUSY"
    assert t4["current_job_id"] == "job-vision-train-002"
    assert t4["allocated_gpu"] == 1.0

    assert cpu["status"] == "IDLE"
    assert cpu["allocated_gpu"] == 0.0
    assert cpu["allocated_cpu"] == 0.0

    # Verify Initial Node Logs (Step 0)
    a100_logs = client.get("/api/v1/nodes/node-gpu-a100-1/logs").json()["logs"]
    assert any("NVIDIA-SMI" in line for line in a100_logs)
    assert any("job-batch-embed-001" in line for line in a100_logs)
    assert not any("SIGTSTP" in line for line in a100_logs)

    t4_logs = client.get("/api/v1/nodes/node-gpu-t4-1/logs").json()["logs"]
    assert any("Tesla T4" in line for line in t4_logs)
    assert any("338 imgs/sec" in line for line in t4_logs)
    assert any("54°C" in line for line in t4_logs)

    cpu_logs = client.get("/api/v1/nodes/node-cpu-highmem-1/logs").json()["logs"]
    assert any("256.0 GB" in line for line in cpu_logs)
    assert any("0 / 256 GB RAM" in line or "256.0 GB" in line for line in cpu_logs)

    # --------------------------------------------------------------------------
    # Step 1 & 2: Action Trigger & Thought Stream Introspection
    # --------------------------------------------------------------------------
    trigger_resp = client.post(
        "/api/v1/scenarios/trigger_critical_job",
        json={
            "name": "urgent-llama3-lora-finetune",
            "deadline_minutes": 45.0,
            "gpu_required": 1.0,
            "memory_required_gb": 64.0,
            "cpu_required": 8.0,
        },
    )
    assert trigger_resp.status_code == 200
    trigger_data = trigger_resp.json()
    assert trigger_data["success"] is True
    decision = trigger_data["decision"]
    assert decision["selected_action"] == "preemption"

    # Verify Quantitative Delta Formatting in Candidate Evaluations
    cand_evals = decision.get("hardware_constraint_analysis", [])
    assert len(cand_evals) >= 1

    cand_map = {c["node_id"]: c for c in cand_evals}
    if "node-gpu-t4-1" in cand_map:
        t4_eval = cand_map["node-gpu-t4-1"]
        assert t4_eval["status"] == "REJECTED"
        assert any("VRAM: 0.0 GB available < 80.0 GB required (-80.0 GB deficit)" in v for v in t4_eval["constraint_violations"])
        assert "yields 16.0 GB VRAM, which is insufficient" in t4_eval["thought_narrative"]

    if "node-gpu-a100-1" in cand_map:
        a100_eval = cand_map["node-gpu-a100-1"]
        assert a100_eval["status"] == "ACCEPTED"
        assert "reclaims 80.0 GB VRAM" in a100_eval["thought_narrative"]

    # --------------------------------------------------------------------------
    # Step 3: Execution & Final State Verification
    # --------------------------------------------------------------------------
    post_state = client.get("/api/v1/cluster/state").json()
    post_jobs = {j["id"]: j for j in post_state["jobs"]}

    assert post_jobs["job-batch-embed-001"]["status"] == "PAUSED"
    
    crit_job_id = trigger_data["job_id"]
    assert post_jobs[crit_job_id]["status"] == "RUNNING"
    assert post_jobs[crit_job_id]["allocated_resource_id"] == "node-gpu-a100-1"

    # Verify Terminal Logs contain Preemption and LoRA Training Metrics
    a100_post_logs = client.get("/api/v1/nodes/node-gpu-a100-1/logs").json()["logs"]
    assert any("SIGTSTP" in line for line in a100_post_logs)
    assert any("SIGCONT" in line for line in a100_post_logs)
    assert any("2,438 tokens/sec" in line for line in a100_post_logs)
    assert any("Loss: 2.1055" in line for line in a100_post_logs)

    # --------------------------------------------------------------------------
    # Step 4: Reset Verification
    # --------------------------------------------------------------------------
    reset_resp = client.post("/api/v1/reset")
    assert reset_resp.status_code == 200
    assert reset_resp.json()["success"] is True
