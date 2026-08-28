"""Unit tests verifying demo environment data integrity and constraints."""

from datetime import datetime, timezone
import pytest

from scheduler.demo.demo_data import create_demo_cluster
from scheduler.domain.enums import JobPriority, JobStatus, ResourceStatus, ResourceType


def test_demo_environment_requirements():
    sim = create_demo_cluster()

    # Constraint 1: At least two compute resources
    resources = sim.resources
    assert len(resources) >= 2
    assert "node-gpu-a100-1" in resources
    assert "node-gpu-t4-1" in resources

    # Constraint 2: At least three workloads
    jobs = sim.jobs
    assert len(jobs) >= 3

    # Constraint 3: Workloads with different priorities
    priorities = {job.priority for job in jobs.values()}
    assert len(priorities) >= 3
    assert JobPriority.LOW in priorities
    assert JobPriority.HIGH in priorities
    assert JobPriority.CRITICAL in priorities

    # Constraint 4: At least one deadline-sensitive workload
    deadline_jobs = [j for j in jobs.values() if j.deadline is not None]
    assert len(deadline_jobs) >= 1
    critical_job = [j for j in deadline_jobs if j.priority == JobPriority.CRITICAL][0]
    assert critical_job.id == "job-llm-finetune-003"
    assert critical_job.status == JobStatus.QUEUED

    # Constraint 5: At least one low-priority workload occupying resources
    low_priority_running = [
        j for j in jobs.values() if j.priority == JobPriority.LOW and j.status == JobStatus.RUNNING
    ]
    assert len(low_priority_running) >= 1
    low_job = low_priority_running[0]
    assert low_job.allocated_resource_id == "node-gpu-a100-1"
    assert resources["node-gpu-a100-1"].status == ResourceStatus.BUSY
    assert resources["node-gpu-a100-1"].current_job_id == low_job.id

    # Snapshot validation
    state = sim.return_cluster_state()
    assert state.overall_gpu_utilization_pct > 0
    assert len(state.running_jobs) >= 2
    assert len(state.queued_jobs) >= 2
