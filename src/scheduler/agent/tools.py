"""Google ADK typed tool wrappers for the Deterministic Scheduler Control Plane and Workflows."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional
from ..control_plane.scheduler import DeterministicScheduler
from ..domain.enums import JobStatus
from ..workflows.models import WorkflowName

if TYPE_CHECKING:
    from ..storage.interfaces import StorageRepository
    from ..workflows.workflow_adapter import WorkflowAdapter


def create_scheduler_tools(
    scheduler: DeterministicScheduler,
    storage_repository: Optional[Any] = None,
    workflow_adapter: Optional[Any] = None,
) -> List[Callable[..., Any]]:
    """Create and bind typed Google ADK tool functions to a DeterministicScheduler instance

    and Workflow execution adapter.
    """
    # Lazy/local default workflow runner if not provided
    runner = workflow_adapter
    if runner is None:
        from ..workflows.workflow_adapter import LocalWorkflowRunner
        runner = LocalWorkflowRunner(scheduler=scheduler, storage_repository=storage_repository)

    def get_cluster_state() -> Dict[str, Any]:
        """Inspect and return a snapshot of current cluster resources, active jobs, and queue status."""
        state = scheduler.inspect_cluster()
        return state.to_dict()

    def get_pending_jobs() -> List[Dict[str, Any]]:
        """Retrieve all currently queued or pending ML jobs waiting for execution in the cluster."""
        queued_jobs = scheduler.inspect_jobs(status=JobStatus.QUEUED)
        pending_jobs = scheduler.inspect_jobs(status=JobStatus.PENDING)
        return [j.to_dict() for j in (queued_jobs + pending_jobs)]

    def get_job(job_id: str) -> Dict[str, Any]:
        """Retrieve detailed information, progress, requirements, and status for a specific job.

        Args:
            job_id: The unique identifier of the job to inspect.
        """
        try:
            job = scheduler.inspect_job(job_id)
            return job.to_dict()
        except Exception as e:
            return {"error": f"Job '{job_id}' not found: {str(e)}", "job_id": job_id}

    def get_job_history(job_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Retrieve historical execution records and performance metrics for jobs from memory or Firestore.

        Args:
            job_id: Optional job identifier to filter history for a specific workload.
        """
        if storage_repository and hasattr(storage_repository, "executions"):
            records = storage_repository.executions.get_job_history(job_id=job_id)
            if records:
                return [r.to_dict() for r in records]

        records = scheduler.inspect_job_history(job_id=job_id)
        return [r.to_dict() for r in records]

    def estimate_resource_requirements(job_id: str) -> Dict[str, Any]:
        """Estimate the compute requirements, deadline urgency, and node compatibility for a workload.

        Args:
            job_id: The unique identifier of the job to evaluate.
        """
        try:
            estimate = scheduler.estimate_resource_requirements(job_id)
            return estimate.to_dict()
        except Exception as e:
            return {"error": f"Failed to estimate requirements for job '{job_id}': {str(e)}", "job_id": job_id}

    def pause_job(job_id: str) -> Dict[str, Any]:
        """Safely pause an active running job and free its allocated compute resource.

        Args:
            job_id: The unique identifier of the running job to pause.
        """
        result = scheduler.pause_job(job_id)
        return result.to_dict()

    def resume_job(job_id: str, resource_id: Optional[str] = None) -> Dict[str, Any]:
        """Resume a paused job on an available compute resource.

        Args:
            job_id: The unique identifier of the paused job to resume.
            resource_id: Optional target compute resource ID. If None, scheduler will auto-select an available resource.
        """
        result = scheduler.resume_job(job_id, resource_id=resource_id)
        return result.to_dict()

    def start_job(job_id: str, resource_id: str) -> Dict[str, Any]:
        """Start a pending or queued job on the designated compute resource after safety validation.

        Args:
            job_id: The unique identifier of the job to start.
            resource_id: The unique identifier of the compute resource to allocate.
        """
        result = scheduler.start_job(job_id, resource_id=resource_id)
        return result.to_dict()

    def change_job_priority(job_id: str, priority: str) -> Dict[str, Any]:
        """Change the scheduling priority of an active or pending job (e.g., 'LOW', 'MEDIUM', 'HIGH', 'CRITICAL').

        Args:
            job_id: The unique identifier of the job.
            priority: The new priority level string ('LOW', 'MEDIUM', 'HIGH', 'CRITICAL').
        """
        result = scheduler.change_job_priority(job_id, priority)
        return result.to_dict()

    def verify_job(job_id: str) -> Dict[str, Any]:
        """Verify the state machine consistency and cluster invariants for a specific job.

        Args:
            job_id: The unique identifier of the job to verify.
        """
        result = scheduler.verify_job(job_id)
        return result.to_dict()

    def get_valid_actions() -> List[Dict[str, Any]]:
        """Query all deterministic, valid, and safe scheduling actions available in the current cluster state."""
        actions = scheduler.get_valid_actions()
        return [a.to_dict() for a in actions]

    def execute_reschedule_workflow(
        target_job_id: str,
        target_resource_id: str,
        preempt_job_id: Optional[str] = None,
        correlation_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Execute a multi-step Cloud Workflow to safely orchestrate validation, preemption,

        allocation, startup, invariant verification, and audit logging.

        Args:
            target_job_id: The job to schedule.
            target_resource_id: The target compute resource.
            preempt_job_id: Optional lower-priority job to preempt before allocation.
            correlation_id: Tracing correlation identifier.
        """
        workflow_res = runner.execute_workflow(
            workflow_name=WorkflowName.MULTI_STEP_RESCHEDULE,
            params={
                "target_job_id": target_job_id,
                "target_resource_id": target_resource_id,
                "preempt_job_id": preempt_job_id,
                "correlation_id": correlation_id,
            },
        )
        return workflow_res.to_dict()

    def execute_failure_recovery_workflow(
        failed_job_id: str,
        target_resource_id: Optional[str] = None,
        correlation_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Execute a multi-step Cloud Workflow to recover a failed workload, discover alternative

        compute resources, restart execution, verify invariants, and record audit outcomes.

        Args:
            failed_job_id: The failed job to recover.
            target_resource_id: Optional target resource ID (if not provided, automatically selected).
            correlation_id: Tracing correlation identifier.
        """
        workflow_res = runner.execute_workflow(
            workflow_name=WorkflowName.FAILURE_RECOVERY,
            params={
                "failed_job_id": failed_job_id,
                "target_resource_id": target_resource_id,
                "correlation_id": correlation_id,
            },
        )
        return workflow_res.to_dict()

    def register_compute_node(
        node_id: str,
        gpu_type: str = "CPU_STANDARD",
        vram_gb: float = 0.0,
        cpu_cores: float = 4.0,
        memory_gb: float = 16.0,
        status: str = "IDLE",
        provider_type: str = "SIMULATED",
        execution_mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Dynamically register a new compute node specification in the cluster without hardcoding.

        Args:
            node_id: The unique identifier for the compute node.
            gpu_type: Accelerator type (e.g. GPU_A100_80GB, GPU_V100_32GB, GPU_T4_16GB, CPU_STANDARD).
            vram_gb: VRAM capacity in GB.
            cpu_cores: Allocatable CPU cores.
            memory_gb: System RAM capacity in GB.
            status: Initial node status ('IDLE', 'BUSY', 'PAUSED', 'OFFLINE', 'MAINTENANCE').
            provider_type: Backend provider ('SIMULATED' or 'GCP').
            execution_mode: Execution mode ('SIMULATED' or 'REAL_GCP'). Defaults to global mode.
        """
        from ..compute_engine.registry import ComputeNodeSpec
        spec = ComputeNodeSpec(
            node_id=node_id,
            gpu_type=gpu_type,
            vram_gb=vram_gb,
            cpu_cores=cpu_cores,
            memory_gb=memory_gb,
            status=status,
            provider_type=provider_type,
            execution_mode=execution_mode,
        )
        if hasattr(scheduler.backend, "register_node"):
            res = scheduler.backend.register_node(spec)
            return res.to_dict()
        elif hasattr(scheduler.backend, "add_resource"):
            res = spec.to_compute_resource()
            scheduler.backend.add_resource(res)
            return res.to_dict()
        return {"error": "Backend does not support dynamic node registration."}

    def list_compute_nodes() -> List[Dict[str, Any]]:
        """List all registered compute nodes, hardware specifications, and real-time utilization."""
        state = scheduler.inspect_cluster()
        return [res.to_dict() for res in state.resources.values()]

    def toggle_compute_mode(
        execution_mode: str,
        node_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Toggle compute execution mode between 'SIMULATED' and 'REAL_GCP' globally or for a specific node.

        Args:
            execution_mode: Target execution mode ('SIMULATED' or 'REAL_GCP').
            node_id: Optional target node ID (if omitted, toggles globally).
        """
        if hasattr(scheduler.backend, "set_execution_mode"):
            return scheduler.backend.set_execution_mode(mode=execution_mode, node_id=node_id)
        return {"error": "Backend does not support execution mode toggling."}

    return [
        get_cluster_state,
        get_pending_jobs,
        get_job,
        get_job_history,
        estimate_resource_requirements,
        pause_job,
        resume_job,
        start_job,
        change_job_priority,
        verify_job,
        get_valid_actions,
        execute_reschedule_workflow,
        execute_failure_recovery_workflow,
        register_compute_node,
        list_compute_nodes,
        toggle_compute_mode,
    ]

