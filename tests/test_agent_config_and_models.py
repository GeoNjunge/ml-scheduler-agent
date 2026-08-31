"""Unit tests for AgentConfig and DecisionRecord data models."""

import os
from datetime import datetime, timezone
import pytest

from scheduler.agent.config import AgentConfig
from scheduler.agent.decision import DecisionRecord


def test_agent_config_defaults_and_env():
    # Test default mock mode when no API key is present
    old_gemini_key = os.environ.get("GEMINI_API_KEY")
    old_google_key = os.environ.get("GOOGLE_API_KEY")
    old_mock_agent = os.environ.get("SCHEDULER_USE_MOCK_AGENT")
    old_backend = os.environ.get("WORKLOAD_BACKEND")
    try:
        if "GEMINI_API_KEY" in os.environ:
            del os.environ["GEMINI_API_KEY"]
        if "GOOGLE_API_KEY" in os.environ:
            del os.environ["GOOGLE_API_KEY"]
        if "SCHEDULER_USE_MOCK_AGENT" in os.environ:
            del os.environ["SCHEDULER_USE_MOCK_AGENT"]
        if "WORKLOAD_BACKEND" in os.environ:
            del os.environ["WORKLOAD_BACKEND"]

        cfg = AgentConfig.from_env()
        assert cfg.use_mock is True
        assert cfg.model_name == "gemini-3.5-flash"

        # Test explicit API key sets use_mock to False
        os.environ["GEMINI_API_KEY"] = "fake-test-key"
        cfg_with_key = AgentConfig.from_env()
        assert cfg_with_key.api_key == "fake-test-key"
        assert cfg_with_key.use_mock is False

        # Test SCHEDULER_USE_MOCK_AGENT override
        os.environ["SCHEDULER_USE_MOCK_AGENT"] = "true"
        cfg_override = AgentConfig.from_env()
        assert cfg_override.use_mock is True

        # Test WORKLOAD_BACKEND=local forces mock
        del os.environ["SCHEDULER_USE_MOCK_AGENT"]
        os.environ["WORKLOAD_BACKEND"] = "local"
        cfg_local = AgentConfig.from_env()
        assert cfg_local.use_mock is True
    finally:
        if old_gemini_key is not None:
            os.environ["GEMINI_API_KEY"] = old_gemini_key
        elif "GEMINI_API_KEY" in os.environ:
            del os.environ["GEMINI_API_KEY"]

        if old_google_key is not None:
            os.environ["GOOGLE_API_KEY"] = old_google_key
        elif "GOOGLE_API_KEY" in os.environ:
            del os.environ["GOOGLE_API_KEY"]

        if old_mock_agent is not None:
            os.environ["SCHEDULER_USE_MOCK_AGENT"] = old_mock_agent
        elif "SCHEDULER_USE_MOCK_AGENT" in os.environ:
            del os.environ["SCHEDULER_USE_MOCK_AGENT"]

        if old_backend is not None:
            os.environ["WORKLOAD_BACKEND"] = old_backend
        elif "WORKLOAD_BACKEND" in os.environ:
            del os.environ["WORKLOAD_BACKEND"]


def test_decision_record_model():
    record = DecisionRecord(
        triggering_event="CRITICAL_JOB_SUBMITTED",
        observed_state={"nodes": 3, "pending_jobs": 1},
        selected_action="preemption",
        affected_job_id="job-llm-001",
        affected_resource_id="node-gpu-1",
        reasoning_summary="Preempted lower-priority job to free GPU for critical job.",
        expected_outcome="Critical job running on node-gpu-1.",
        actual_outcome="Critical job verified in RUNNING state.",
        success=True,
        actions_taken=[
            {"tool": "pause_job", "job_id": "job-low-001"},
            {"tool": "start_job", "job_id": "job-llm-001"},
            {"tool": "verify_job", "job_id": "job-llm-001"},
        ],
    )

    assert record.triggering_event == "CRITICAL_JOB_SUBMITTED"
    assert record.selected_action == "preemption"
    assert record.affected_job_id == "job-llm-001"
    assert record.affected_resource_id == "node-gpu-1"
    assert record.success is True
    assert len(record.actions_taken) == 3

    # Dict serialization
    d = record.to_dict()
    assert isinstance(d, dict)
    assert d["triggering_event"] == "CRITICAL_JOB_SUBMITTED"
    assert d["selected_action"] == "preemption"
    assert d["success"] is True
    assert "timestamp" in d
