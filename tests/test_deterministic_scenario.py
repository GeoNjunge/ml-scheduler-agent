"""Automated scenario tests demonstrating deterministic scheduling, safety validation,

and safe preemption workflow (Requirement 5).

Scenario Steps:
1. A low-priority hyperparameter sweep job is running on a resource.
2. A critical LLM fine-tuning job arrives.
3. The critical job cannot run due to capacity limits.
4. The scheduler identifies the low-priority job can safely be preempted.
5. The scheduler pauses the low-priority job.
6. The scheduler starts the critical job on the released resource.
7. The scheduler verifies the resulting cluster state.
"""

from datetime import datetime, timedelta, timezone
import pytest

from scheduler.control_plane import (
    DeterministicScheduler,
    evaluate_preemption,
    find_preemption_candidates,
    get_valid_actions,
)
from scheduler.domain.enums import (
    JobPriority,
    JobStatus,
    ResourceStatus,
    ResourceType,
    WorkloadType,
)
from scheduler.domain.resource import ComputeResource
from scheduler.simulator.simulator import ClusterSimulator


def test_phase_2_deterministic_preemption_scenario():
    """Demonstrates complete 7-step deterministic scenario."""
    # --------------------------------------------------------------------------
    # Setup Cluster
    # --------------------------------------------------------------------------
    start_time = datetime(2026, 8, 27, 9, 0, 0, tzinfo=timezone.utc)
    sim = ClusterSimulator(start_time=start_time)
    scheduler = DeterministicScheduler(backend=sim)

    # Add single A100 GPU compute resource
    gpu_node = ComputeResource(
        id="node-gpu-a100-1",
        resource_type=ResourceType.GPU_A100_80GB,
        cpu_capacity=16.0,
        memory_capacity_gb=64.0,
        gpu_capacity=1.0,
    )
    sim.add_resource(gpu_node)

    # --------------------------------------------------------------------------
    # Step 1: A low-priority hyperparameter sweep job is running on a resource.
    # --------------------------------------------------------------------------
    hparam_job = sim.create_job(
        id="job-hparam-sweep-001",
        name="hyperparameter-grid-search-resnet",
        workload_type=WorkloadType.TRAINING,
        priority=JobPriority.LOW,
        cpu_required=4.0,
        memory_required_gb=32.0,
        gpu_required=1.0,
        estimated_runtime_minutes=180.0,
    )
    sim.submit_job(hparam_job.id)

    # Scheduler starts the low-priority job
    start_res_low = scheduler.start_job(hparam_job.id, gpu_node.id)
    assert start_res_low.success is True, f"Failed to start low priority job: {start_res_low.message}"
    assert hparam_job.status == JobStatus.RUNNING
    assert hparam_job.allocated_resource_id == gpu_node.id
    assert gpu_node.status == ResourceStatus.BUSY
    assert gpu_node.current_job_id == hparam_job.id

    # Advance 15 minutes of execution
    scheduler.advance_time(15.0)
    assert hparam_job.elapsed_runtime_minutes == 15.0

    # --------------------------------------------------------------------------
    # Step 2: A critical LLM fine-tuning job arrives.
    # --------------------------------------------------------------------------
    critical_job = sim.create_job(
        id="job-llm-finetune-002",
        name="urgent-llama3-safety-alignment",
        workload_type=WorkloadType.FINE_TUNING,
        priority=JobPriority.CRITICAL,
        cpu_required=8.0,
        memory_required_gb=64.0,
        gpu_required=1.0,
        estimated_runtime_minutes=45.0,
        deadline=sim.current_time + timedelta(minutes=60),  # Urgent 60 min deadline!
    )
    sim.submit_job(critical_job.id)
    assert critical_job.status == JobStatus.QUEUED
    assert critical_job.id in sim.queue

    # --------------------------------------------------------------------------
    # Step 3: The critical job cannot run due to capacity limits.
    # --------------------------------------------------------------------------
    # Direct attempt to start critical job on occupied node-gpu-a100-1 must be rejected safely
    attempt_start = scheduler.start_job(critical_job.id, gpu_node.id)
    assert attempt_start.success is False, "Safety validation failed: should not allow starting on occupied resource!"
    assert "Capacity violation" in attempt_start.message or "occupied by job" in attempt_start.message
    assert attempt_start.state_changes == []

    # Verify cluster state was NOT mutated
    assert critical_job.status == JobStatus.QUEUED
    assert hparam_job.status == JobStatus.RUNNING
    assert gpu_node.current_job_id == hparam_job.id

    # --------------------------------------------------------------------------
    # Step 4: The scheduler identifies the low-priority job can safely be preempted.
    # --------------------------------------------------------------------------
    # 4a. Query valid actions from scheduler
    valid_actions = scheduler.get_valid_actions()
    assert len(valid_actions) > 0

    preemption_actions = [
        a for a in valid_actions
        if a.action == "pause_job" and a.target_for_job_id == critical_job.id
    ]
    assert len(preemption_actions) >= 1, "Scheduler failed to identify preemption action for critical job!"
    chosen_action = preemption_actions[0]
    assert chosen_action.job_id == hparam_job.id
    assert chosen_action.resource_id == gpu_node.id
    assert "Preempt lower-priority job" in chosen_action.reason

    # 4b. Verify policy evaluation
    preempt_eval = evaluate_preemption(hparam_job, critical_job, gpu_node, sim.current_time)
    assert preempt_eval.is_preemptible is True
    assert preempt_eval.priority_diff > 0

    candidates = find_preemption_candidates(scheduler.inspect_cluster(), critical_job)
    assert len(candidates) == 1
    assert candidates[0].running_job_id == hparam_job.id
    assert candidates[0].is_safe is True

    # --------------------------------------------------------------------------
    # Step 5: The scheduler pauses the low-priority job.
    # --------------------------------------------------------------------------
    pause_res = scheduler.pause_job(hparam_job.id)
    assert pause_res.success is True, f"Failed to pause job: {pause_res.message}"
    assert hparam_job.status == JobStatus.PAUSED
    assert hparam_job.allocated_resource_id is None
    assert gpu_node.status == ResourceStatus.IDLE
    assert gpu_node.current_job_id is None
    assert "job:job-hparam-sweep-001:status=PAUSED" in pause_res.state_changes
    assert "resource:node-gpu-a100-1:status=IDLE" in pause_res.state_changes

    # --------------------------------------------------------------------------
    # Step 6: The scheduler starts the critical job on the released resource.
    # --------------------------------------------------------------------------
    start_res_crit = scheduler.start_job(critical_job.id, gpu_node.id)
    assert start_res_crit.success is True, f"Failed to start critical job: {start_res_crit.message}"
    assert critical_job.status == JobStatus.RUNNING
    assert critical_job.allocated_resource_id == gpu_node.id
    assert critical_job.id not in sim.queue
    assert gpu_node.status == ResourceStatus.BUSY
    assert gpu_node.current_job_id == critical_job.id
    assert "job:job-llm-finetune-002:status=RUNNING" in start_res_crit.state_changes

    # --------------------------------------------------------------------------
    # Step 7: The scheduler verifies the resulting cluster state.
    # --------------------------------------------------------------------------
    # Verify individual jobs
    verify_crit = scheduler.verify_job(critical_job.id)
    assert verify_crit.success is True, f"Critical job verification failed: {verify_crit.message}"
    assert verify_crit.details["job_status"] == "RUNNING"
    assert verify_crit.details["allocated_resource_id"] == gpu_node.id

    verify_low = scheduler.verify_job(hparam_job.id)
    assert verify_low.success is True, f"Low-priority job verification failed: {verify_low.message}"
    assert verify_low.details["job_status"] == "PAUSED"
    assert verify_low.details["allocated_resource_id"] is None

    # Verify overall cluster consistency
    cluster_verification = scheduler.verify_cluster()
    assert cluster_verification.success is True, f"Cluster verification failed: {cluster_verification.message}"

    # Verify state snapshot numbers
    state = scheduler.inspect_cluster()
    assert len(state.running_jobs) == 1
    assert state.running_jobs[0].id == critical_job.id
    assert len(state.paused_jobs) == 1
    assert state.paused_jobs[0].id == hparam_job.id
    assert len(state.queued_jobs) == 0

    # --------------------------------------------------------------------------
    # Additional Post-Scenario Verification: Critical job completes & low job resumes
    # --------------------------------------------------------------------------
    # Advance time 45 minutes for critical job to complete
    scheduler.advance_time(45.0)
    assert critical_job.status == JobStatus.COMPLETED
    assert gpu_node.status == ResourceStatus.IDLE

    # Now valid actions should include resuming the paused low-priority job!
    post_actions = scheduler.get_valid_actions()
    resume_actions = [a for a in post_actions if a.action == "resume_job" and a.job_id == hparam_job.id]
    assert len(resume_actions) == 1
    assert resume_actions[0].resource_id == gpu_node.id

    # Resume low-priority job
    resume_res = scheduler.resume_job(hparam_job.id, gpu_node.id)
    assert resume_res.success is True
    assert hparam_job.status == JobStatus.RUNNING
    assert hparam_job.allocated_resource_id == gpu_node.id
    assert hparam_job.elapsed_runtime_minutes == 15.0  # Retained progress!

    # Final cluster verification
    final_verif = scheduler.verify_cluster()
    assert final_verif.success is True
