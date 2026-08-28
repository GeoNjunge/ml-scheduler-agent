"""Google Cloud Workflows execution adapters (Local In-Memory & Cloud Workflows)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime, timezone
import json
import logging
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Union
import uuid

from ..agent.decision import DecisionRecord
from ..control_plane.scheduler import DeterministicScheduler
from ..domain.enums import JobStatus
from .models import WorkflowExecutionResult, WorkflowName, WorkflowStepRecord

if TYPE_CHECKING:
    from ..storage.interfaces import StorageRepository

logger = logging.getLogger(__name__)


class WorkflowAdapter(ABC):
    """Abstract interface for multi-step workflow pipeline execution."""

    @abstractmethod
    def execute_workflow(
        self,
        workflow_name: Union[WorkflowName, str],
        params: Dict[str, Any],
    ) -> WorkflowExecutionResult:
        """Execute a registered multi-step workflow pipeline with the given parameters."""
        pass


class LocalWorkflowRunner(WorkflowAdapter):
    """Local, in-process deterministic orchestrator executing multi-step step functions

    safely on top of the Deterministic Scheduler and Storage Repositories.
    """

    def __init__(
        self,
        scheduler: DeterministicScheduler,
        storage_repository: Optional[StorageRepository] = None,
    ) -> None:
        self.scheduler = scheduler
        self.storage_repository = storage_repository

    def execute_workflow(
        self,
        workflow_name: Union[WorkflowName, str],
        params: Dict[str, Any],
    ) -> WorkflowExecutionResult:
        """Validate workflow identity and dispatch to corresponding step function pipeline."""
        # Validate pre-approved workflow name (Security Invariant)
        try:
            name_enum = WorkflowName(workflow_name)
        except ValueError:
            raise ValueError(
                f"Security Rejection: Unauthorized workflow '{workflow_name}'. "
                f"Allowed workflows: {[w.value for w in WorkflowName]}"
            )

        correlation_id = params.get("correlation_id") or str(uuid.uuid4())
        execution_id = str(uuid.uuid4())
        started_at = datetime.now(timezone.utc)

        if name_enum == WorkflowName.MULTI_STEP_RESCHEDULE:
            return self._run_multi_step_reschedule(execution_id, correlation_id, started_at, params)
        elif name_enum == WorkflowName.FAILURE_RECOVERY:
            return self._run_failure_recovery(execution_id, correlation_id, started_at, params)
        else:
            raise NotImplementedError(f"Workflow '{name_enum}' is not yet implemented in LocalWorkflowRunner.")

    def _run_multi_step_reschedule(
        self,
        execution_id: str,
        correlation_id: str,
        started_at: datetime,
        params: Dict[str, Any],
    ) -> WorkflowExecutionResult:
        """Executes multi_step_reschedule pipeline:

        Step 1: Validate parameters
        Step 2: Validate resource compatibility
        Step 3: Pause conflicting workload (if preemption required)
        Step 4: Allocate capacity check
        Step 5: Start target workload
        Step 6: Verify resulting state invariants
        Step 7: Record audit decision
        """
        steps: List[WorkflowStepRecord] = []
        target_job_id = params.get("target_job_id")
        target_resource_id = params.get("target_resource_id")
        preempt_job_id = params.get("preempt_job_id")

        if not target_job_id or not target_resource_id:
            error_msg = "Missing required parameters: 'target_job_id' and 'target_resource_id' must be specified."
            steps.append(WorkflowStepRecord(
                step_number=1,
                step_name="validate_parameters",
                status="FAILED",
                error=error_msg,
            ))
            return WorkflowExecutionResult(
                execution_id=execution_id,
                workflow_name=WorkflowName.MULTI_STEP_RESCHEDULE.value,
                correlation_id=correlation_id,
                success=False,
                status="FAILED",
                steps=steps,
                error=error_msg,
                started_at=started_at,
                completed_at=datetime.now(timezone.utc),
            )

        # Step 1: Validate parameters against current cluster state
        try:
            target_job = self.scheduler.inspect_job(target_job_id)
            target_res = self.scheduler.backend.get_resource(target_resource_id)
            if not target_res:
                raise ValueError(f"Target compute resource '{target_resource_id}' does not exist.")
            steps.append(WorkflowStepRecord(
                step_number=1,
                step_name="validate_parameters",
                status="SUCCESS",
                output={"job_id": target_job_id, "resource_id": target_resource_id, "priority": target_job.priority.name},
            ))
        except Exception as e:
            err = f"Parameter validation failed: {str(e)}"
            steps.append(WorkflowStepRecord(step_number=1, step_name="validate_parameters", status="FAILED", error=err))
            return self._fail_workflow(WorkflowName.MULTI_STEP_RESCHEDULE.value, execution_id, correlation_id, steps, err, started_at)

        # Step 2: Validate target job and target resource compatibility
        try:
            compat = self.scheduler.estimate_resource_requirements(target_job_id)
            compat_list = getattr(compat, "compatible_resource_ids", None) or getattr(compat, "eligible_resource_ids", [])
            if not compat_list or target_resource_id not in compat_list:
                raise ValueError(f"Resource '{target_resource_id}' is incompatible with job '{target_job_id}'.")
            steps.append(WorkflowStepRecord(
                step_number=2,
                step_name="validate_compatibility",
                status="SUCCESS",
                output={"estimated_runtime_minutes": compat.estimated_runtime_minutes, "urgency": compat.urgency_level},
            ))
        except Exception as e:
            err = f"Compatibility check failed: {str(e)}"
            steps.append(WorkflowStepRecord(step_number=2, step_name="validate_compatibility", status="FAILED", error=err))
            return self._fail_workflow(WorkflowName.MULTI_STEP_RESCHEDULE.value, execution_id, correlation_id, steps, err, started_at)

        # Step 3: Pause conflicting workload if preemption is required
        if preempt_job_id:
            try:
                pause_res = self.scheduler.pause_job(preempt_job_id)
                if not pause_res.success:
                    raise RuntimeError(f"Failed to pause preempted job '{preempt_job_id}': {pause_res.message}")
                steps.append(WorkflowStepRecord(
                    step_number=3,
                    step_name="pause_conflicting_workload",
                    status="SUCCESS",
                    output={"paused_job_id": preempt_job_id, "action": pause_res.action},
                ))
            except Exception as e:
                err = f"Preemption pause failed: {str(e)}"
                steps.append(WorkflowStepRecord(step_number=3, step_name="pause_conflicting_workload", status="FAILED", error=err))
                return self._fail_workflow(WorkflowName.MULTI_STEP_RESCHEDULE.value, execution_id, correlation_id, steps, err, started_at)
        else:
            steps.append(WorkflowStepRecord(
                step_number=3,
                step_name="pause_conflicting_workload",
                status="SKIPPED",
                output={"reason": "No preemption required"},
            ))

        # Step 4: Allocate capacity check
        try:
            res_after_pause = self.scheduler.backend.get_resource(target_resource_id)
            if not res_after_pause or not res_after_pause.is_available:
                raise RuntimeError(f"Resource '{target_resource_id}' is unavailable for allocation.")
            steps.append(WorkflowStepRecord(
                step_number=4,
                step_name="allocate_resource",
                status="SUCCESS",
                output={"resource_id": target_resource_id, "is_available": True},
            ))
        except Exception as e:
            err = f"Resource allocation validation failed: {str(e)}"
            steps.append(WorkflowStepRecord(step_number=4, step_name="allocate_resource", status="FAILED", error=err))
            return self._fail_workflow(WorkflowName.MULTI_STEP_RESCHEDULE.value, execution_id, correlation_id, steps, err, started_at)

        # Step 5: Start the target workload on the allocated resource
        try:
            if target_job.status == JobStatus.PAUSED:
                start_res = self.scheduler.resume_job(target_job_id, resource_id=target_resource_id)
            else:
                start_res = self.scheduler.start_job(target_job_id, resource_id=target_resource_id)

            if not start_res.success:
                raise RuntimeError(f"Failed to start target job '{target_job_id}': {start_res.message}")
            steps.append(WorkflowStepRecord(
                step_number=5,
                step_name="start_target_workload",
                status="SUCCESS",
                output={"started_job_id": target_job_id, "resource_id": target_resource_id},
            ))
        except Exception as e:
            err = f"Workload start failed: {str(e)}"
            steps.append(WorkflowStepRecord(step_number=5, step_name="start_target_workload", status="FAILED", error=err))
            return self._fail_workflow(WorkflowName.MULTI_STEP_RESCHEDULE.value, execution_id, correlation_id, steps, err, started_at)

        # Step 6: Verify resulting state invariants
        try:
            job_verif = self.scheduler.verify_job(target_job_id)
            cluster_verif = self.scheduler.verify_cluster()
            if not job_verif.success or not cluster_verif.success:
                inv_err = job_verif.message or cluster_verif.message or "Invariant verification failed."
                raise RuntimeError(inv_err)
            steps.append(WorkflowStepRecord(
                step_number=6,
                step_name="verify_invariants",
                status="SUCCESS",
                output={"job_verified": True, "cluster_verified": True},
            ))
        except Exception as e:
            err = f"Verification step failed: {str(e)}"
            steps.append(WorkflowStepRecord(step_number=6, step_name="verify_invariants", status="FAILED", error=err))
            return self._fail_workflow(WorkflowName.MULTI_STEP_RESCHEDULE.value, execution_id, correlation_id, steps, err, started_at)

        # Step 7: Record audit decision
        affected_jobs = [target_job_id]
        if preempt_job_id:
            affected_jobs.append(preempt_job_id)

        decision = DecisionRecord(
            correlation_id=correlation_id,
            triggering_event="WORKFLOW_MULTI_STEP_RESCHEDULE",
            selected_action="multi_step_reschedule",
            affected_job_id=target_job_id,
            affected_resource_id=target_resource_id,
            affected_job_ids=affected_jobs,
            affected_resource_ids=[target_resource_id],
            reasoning_summary=f"Successfully executed 7-step reschedule pipeline for job '{target_job_id}' on resource '{target_resource_id}'. Preempted: {preempt_job_id}.",
            expected_outcome=f"Target job '{target_job_id}' running safely on '{target_resource_id}'.",
            actual_outcome=f"Target job '{target_job_id}' verified RUNNING on '{target_resource_id}'.",
            success=True,
            actions_taken=[s.to_dict() for s in steps],
        )

        if self.storage_repository and hasattr(self.storage_repository, "decisions"):
            try:
                self.storage_repository.decisions.save_decision(decision)
            except Exception as e:
                logger.warning(f"Could not persist workflow decision record: {str(e)}")

        steps.append(WorkflowStepRecord(
            step_number=7,
            step_name="record_decision",
            status="SUCCESS",
            output={"decision_id": decision.decision_id},
        ))

        return WorkflowExecutionResult(
            execution_id=execution_id,
            workflow_name=WorkflowName.MULTI_STEP_RESCHEDULE.value,
            correlation_id=correlation_id,
            success=True,
            status="SUCCESS",
            steps=steps,
            decision_record=decision,
            outputs={"target_job_id": target_job_id, "target_resource_id": target_resource_id, "preempt_job_id": preempt_job_id},
            started_at=started_at,
            completed_at=datetime.now(timezone.utc),
        )

    def _run_failure_recovery(
        self,
        execution_id: str,
        correlation_id: str,
        started_at: datetime,
        params: Dict[str, Any],
    ) -> WorkflowExecutionResult:
        """Executes failure_recovery pipeline:

        Step 1: Inspect failure details
        Step 2: Inspect available alternative resources
        Step 3: Select recovery action
        Step 4: Execute recovery action
        Step 5: Verify recovered state
        Step 6: Record recovery outcome
        """
        steps: List[WorkflowStepRecord] = []
        failed_job_id = params.get("failed_job_id")
        preferred_resource_id = params.get("target_resource_id")

        if not failed_job_id:
            err_msg = "Missing required parameter 'failed_job_id'."
            steps.append(WorkflowStepRecord(step_number=1, step_name="inspect_failure", status="FAILED", error=err_msg))
            return self._fail_workflow(WorkflowName.FAILURE_RECOVERY.value, execution_id, correlation_id, steps, err_msg, started_at)

        # Step 1: Inspect job failure details
        try:
            failed_job = self.scheduler.inspect_job(failed_job_id)
            steps.append(WorkflowStepRecord(
                step_number=1,
                step_name="inspect_failure",
                status="SUCCESS",
                output={"job_id": failed_job_id, "status": failed_job.status.value, "failure_reason": failed_job.failure_reason},
            ))
        except Exception as e:
            err = f"Failed to inspect failure details: {str(e)}"
            steps.append(WorkflowStepRecord(step_number=1, step_name="inspect_failure", status="FAILED", error=err))
            return self._fail_workflow(WorkflowName.FAILURE_RECOVERY.value, execution_id, correlation_id, steps, err, started_at)

        # Step 2: Inspect alternative resources
        selected_resource_id: Optional[str] = preferred_resource_id
        try:
            if not selected_resource_id:
                reqs = self.scheduler.estimate_resource_requirements(failed_job_id)
                cluster = self.scheduler.inspect_cluster()
                candidate_ids = getattr(reqs, "compatible_resource_ids", []) or getattr(reqs, "eligible_resource_ids", [])
                for res_id in candidate_ids:
                    res = cluster.resources.get(res_id)
                    if res and res.is_available:
                        selected_resource_id = res_id
                        break
            if not selected_resource_id:
                raise RuntimeError(f"No available compatible resources found for recovering job '{failed_job_id}'.")
            steps.append(WorkflowStepRecord(
                step_number=2,
                step_name="find_alternative_resource",
                status="SUCCESS",
                output={"selected_resource_id": selected_resource_id},
            ))
        except Exception as e:
            err = f"Alternative resource discovery failed: {str(e)}"
            steps.append(WorkflowStepRecord(step_number=2, step_name="find_alternative_resource", status="FAILED", error=err))
            return self._fail_workflow(WorkflowName.FAILURE_RECOVERY.value, execution_id, correlation_id, steps, err, started_at)

        # Step 3: Select recovery action (retry / restart on alternative node)
        action_name = "restart_job"
        steps.append(WorkflowStepRecord(
            step_number=3,
            step_name="select_recovery_action",
            status="SUCCESS",
            output={"action": action_name, "target_resource_id": selected_resource_id},
        ))

        # Step 4: Execute recovery action
        try:
            failed_job = self.scheduler.inspect_job(failed_job_id)
            if failed_job.status == JobStatus.FAILED:
                failed_job.status = JobStatus.QUEUED
                failed_job.failure_reason = None
                failed_job.allocated_resource_id = None

            start_res = self.scheduler.start_job(failed_job_id, resource_id=selected_resource_id)
            if not start_res.success:
                raise RuntimeError(f"Recovery start failed: {start_res.message}")
            steps.append(WorkflowStepRecord(
                step_number=4,
                step_name="execute_recovery_action",
                status="SUCCESS",
                output={"job_id": failed_job_id, "allocated_resource_id": selected_resource_id},
            ))
        except Exception as e:
            err = f"Execution of recovery action failed: {str(e)}"
            steps.append(WorkflowStepRecord(step_number=4, step_name="execute_recovery_action", status="FAILED", error=err))
            return self._fail_workflow(WorkflowName.FAILURE_RECOVERY.value, execution_id, correlation_id, steps, err, started_at)

        # Step 5: Verify recovered state
        try:
            verif = self.scheduler.verify_job(failed_job_id)
            if not verif.success:
                raise RuntimeError(verif.message or "Post-recovery verification failed.")
            steps.append(WorkflowStepRecord(
                step_number=5,
                step_name="verify_recovered_state",
                status="SUCCESS",
                output={"verified": True},
            ))
        except Exception as e:
            err = f"Recovery verification failed: {str(e)}"
            steps.append(WorkflowStepRecord(step_number=5, step_name="verify_recovered_state", status="FAILED", error=err))
            return self._fail_workflow(WorkflowName.FAILURE_RECOVERY.value, execution_id, correlation_id, steps, err, started_at)

        # Step 6: Record recovery outcome
        decision = DecisionRecord(
            correlation_id=correlation_id,
            triggering_event="WORKFLOW_FAILURE_RECOVERY",
            selected_action="failure_recovery",
            affected_job_id=failed_job_id,
            affected_resource_id=selected_resource_id,
            reasoning_summary=f"Recovered failed job '{failed_job_id}' and restarted on node '{selected_resource_id}'.",
            expected_outcome=f"Job '{failed_job_id}' restarted and running on '{selected_resource_id}'.",
            actual_outcome=f"Job '{failed_job_id}' verified RUNNING on '{selected_resource_id}'.",
            success=True,
            actions_taken=[s.to_dict() for s in steps],
        )
        if self.storage_repository and hasattr(self.storage_repository, "decisions"):
            try:
                self.storage_repository.decisions.save_decision(decision)
            except Exception as e:
                logger.warning(f"Could not persist recovery decision: {str(e)}")

        steps.append(WorkflowStepRecord(
            step_number=6,
            step_name="record_recovery_outcome",
            status="SUCCESS",
            output={"decision_id": decision.decision_id},
        ))

        return WorkflowExecutionResult(
            execution_id=execution_id,
            workflow_name=WorkflowName.FAILURE_RECOVERY.value,
            correlation_id=correlation_id,
            success=True,
            status="SUCCESS",
            steps=steps,
            decision_record=decision,
            outputs={"failed_job_id": failed_job_id, "recovered_resource_id": selected_resource_id},
            started_at=started_at,
            completed_at=datetime.now(timezone.utc),
        )

    def _fail_workflow(
        self,
        workflow_name: str,
        execution_id: str,
        correlation_id: str,
        steps: List[WorkflowStepRecord],
        error_msg: str,
        started_at: datetime,
    ) -> WorkflowExecutionResult:
        """Construct failure execution result and log failure decision."""
        failed_decision = DecisionRecord(
            correlation_id=correlation_id,
            triggering_event=f"WORKFLOW_{workflow_name.upper()}_HALTED",
            selected_action="workflow_execution_failed",
            reasoning_summary=f"Workflow '{workflow_name}' halted due to error: {error_msg}",
            expected_outcome="Complete multi-step execution pipeline.",
            actual_outcome=f"Workflow failed at step {len(steps)}: {error_msg}",
            success=False,
            actions_taken=[s.to_dict() for s in steps],
        )

        if self.storage_repository and hasattr(self.storage_repository, "decisions"):
            try:
                self.storage_repository.decisions.save_decision(failed_decision)
            except Exception:
                pass

        return WorkflowExecutionResult(
            execution_id=execution_id,
            workflow_name=workflow_name,
            correlation_id=correlation_id,
            success=False,
            status="FAILED",
            steps=steps,
            error=error_msg,
            decision_record=failed_decision,
            started_at=started_at,
            completed_at=datetime.now(timezone.utc),
        )


class CloudWorkflowsAdapter(WorkflowAdapter):
    """Google Cloud Workflows production adapter invoking workflows via GCP client / REST API."""

    def __init__(
        self,
        project_id: Optional[str] = None,
        location: str = "us-central1",
    ) -> None:
        self.project_id = project_id
        self.location = location
        try:
            from google.cloud import workflows_v1
            self.executions_client = workflows_v1.ExecutionsClient()
        except Exception as e:
            logger.warning(f"Cloud Workflows client initialization failed: {str(e)}")
            self.executions_client = None

    def execute_workflow(
        self,
        workflow_name: Union[WorkflowName, str],
        params: Dict[str, Any],
    ) -> WorkflowExecutionResult:
        """Trigger a Cloud Workflows execution on GCP."""
        if self.executions_client is None or not self.project_id:
            raise RuntimeError("Cloud Workflows client is not configured with GCP credentials.")

        name_str = workflow_name.value if isinstance(workflow_name, WorkflowName) else str(workflow_name)
        parent = f"projects/{self.project_id}/locations/{self.location}/workflows/{name_str}"
        execution = {"argument": json.dumps(params)}

        response = self.executions_client.create_execution(parent=parent, execution=execution)
        return WorkflowExecutionResult(
            execution_id=response.name,
            workflow_name=name_str,
            correlation_id=params.get("correlation_id", "cloud-corr-id"),
            success=True,
            status="SUCCESS",
            outputs={"gcp_execution_name": response.name},
        )
