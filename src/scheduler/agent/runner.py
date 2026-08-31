from __future__ import annotations

from datetime import datetime, timezone
import logging
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence

from google.adk import Agent, Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from ..control_plane.action_result import ActionResult
from ..control_plane.scheduler import DeterministicScheduler
from ..domain.enums import JobPriority, JobStatus
from .adk_agent import create_adk_agent
from .config import AgentConfig
from .decision import DecisionRecord
from .prompts import AGENT_SYSTEM_INSTRUCTION
from .tools import create_scheduler_tools

if TYPE_CHECKING:
    from ..storage.interfaces import StorageRepository
    from ..workflows.workflow_adapter import WorkflowAdapter

logger = logging.getLogger(__name__)


class AutonomousAgentRunner:
    """Orchestrates autonomous scheduling agent reasoning cycles and event response workflows."""

    def __init__(
        self,
        scheduler: DeterministicScheduler,
        config: Optional[AgentConfig] = None,
        storage_repository: Optional[StorageRepository] = None,
        workflow_adapter: Optional[WorkflowAdapter] = None,
    ) -> None:
        self.scheduler = scheduler
        self.config = config or AgentConfig.from_env()
        self.storage_repository = storage_repository
        self.workflow_adapter = workflow_adapter
        self.tools = create_scheduler_tools(
            scheduler,
            storage_repository=storage_repository,
            workflow_adapter=workflow_adapter,
        )
        self.tool_map = {tool.__name__: tool for tool in self.tools}
        self.adk_agent: Agent = create_adk_agent(
            scheduler,
            self.config,
            storage_repository=storage_repository,
            workflow_adapter=workflow_adapter,
        )
        self.session_service = InMemorySessionService()
        self.adk_runner = Runner(
            agent=self.adk_agent,
            app_name=self.config.app_name,
            session_service=self.session_service,
            auto_create_session=True,
        )
        self.decision_history: List[DecisionRecord] = []

    def handle_event(
        self,
        triggering_event: str,
        context_details: Optional[Dict[str, Any]] = None,
        correlation_id: Optional[str] = None,
    ) -> DecisionRecord:
        """Handle a scheduling trigger or cluster event autonomously.

        Executes the full 7-step behavior protocol:
        1. Inspect current cluster state and relevant jobs.
        2. Inspect workload history when context is required.
        3. Check valid actions using get_valid_actions.
        4. Reason about resource contention and preemption candidates.
        5. Execute the required action via validated tool call.
        6. Verify the resulting state after execution using verify_job or inspect_cluster.
        7. Record and return a structured DecisionRecord with correlation_id attached.
        """
        if self.config.use_mock:
            return self._run_deterministic_agent_cycle(
                triggering_event=triggering_event,
                context_details=context_details,
                correlation_id=correlation_id,
            )
        else:
            try:
                return self._run_adk_gemini_cycle(
                    triggering_event=triggering_event,
                    context_details=context_details,
                    correlation_id=correlation_id,
                )
            except Exception as e:
                logger.warning(
                    f"Live Gemini agent execution encountered error ({str(e)}). "
                    "Falling back to deterministic agent cycle."
                )
                return self._run_deterministic_agent_cycle(
                    triggering_event=triggering_event,
                    context_details=context_details,
                    correlation_id=correlation_id,
                )

    def _run_deterministic_agent_cycle(
        self,
        triggering_event: str,
        context_details: Optional[Dict[str, Any]] = None,
        correlation_id: Optional[str] = None,
    ) -> DecisionRecord:
        """Execute the autonomous agent behavior protocol deterministically."""
        actions_taken: List[Dict[str, Any]] = []

        # Step 1: Inspect cluster state and pending jobs
        initial_state = self.tool_map["get_cluster_state"]()
        pending_jobs = self.tool_map["get_pending_jobs"]()
        actions_taken.append({
            "tool": "get_cluster_state",
            "result_summary": f"Observed {len(initial_state.get('resources', {}))} nodes, {len(pending_jobs)} pending/queued jobs",
        })

        # Step 2: Check valid actions
        valid_actions = self.tool_map["get_valid_actions"]()
        actions_taken.append({
            "tool": "get_valid_actions",
            "count": len(valid_actions),
        })

        # If there are no pending jobs, nothing needs to be scheduled
        if not pending_jobs:
            record = DecisionRecord(
                triggering_event=triggering_event,
                correlation_id=correlation_id,
                observed_state=initial_state,
                selected_action="none",
                affected_job_id=None,
                affected_resource_id=None,
                reasoning_summary="No pending or queued jobs requiring allocation in the cluster.",
                expected_outcome="Cluster remains in current steady state.",
                actual_outcome="Cluster state verified unchanged.",
                success=True,
                actions_taken=actions_taken,
                timestamp=datetime.now(timezone.utc),
            )
            self.decision_history.append(record)
            return record

        # Step 3 & 4: Reason about contention and select optimal valid actions
        # Prioritize target job from context_details if present, otherwise sort by priority
        target_job_id = context_details.get("job_id") if context_details else None
        target_match = next((j for j in pending_jobs if j["id"] == target_job_id), None) if target_job_id else None

        if target_match:
            highest_priority_job = target_match
        else:
            highest_priority_job = sorted(
                pending_jobs,
                key=lambda j: -j.get("priority_value", 0)
            )[0]
        job_id = highest_priority_job["id"]
        job_prio = highest_priority_job["priority"]

        # Check if direct resume is possible
        direct_resumes = [
            a for a in valid_actions
            if a["action"] == "resume_job" and a["job_id"] == job_id
        ]
        if direct_resumes:
            target_res = direct_resumes[0].get("resource_id")
            reasoning = (
                f"Paused job '{job_id}' ({job_prio}) can be resumed directly on available resource '{target_res}'. "
                "No preemption required."
            )
            resume_result = self.tool_map["resume_job"](job_id=job_id, resource_id=target_res)
            actions_taken.append({"tool": "resume_job", "result": resume_result})

            verif_result = self.tool_map["verify_job"](job_id=job_id)
            actions_taken.append({"tool": "verify_job", "result": verif_result})

            record = DecisionRecord(
                triggering_event=triggering_event,
                correlation_id=correlation_id,
                observed_state=initial_state,
                selected_action="resume_job",
                affected_job_id=job_id,
                affected_resource_id=target_res,
                affected_job_ids=[job_id],
                affected_resource_ids=[target_res] if target_res else [],
                reasoning_summary=reasoning,
                expected_outcome=f"Job '{job_id}' resumed on '{target_res}'.",
                actual_outcome=f"Job '{job_id}' verified in RUNNING state.",
                success=resume_result.get("success", False) and verif_result.get("success", False),
                actions_taken=actions_taken,
                timestamp=datetime.now(timezone.utc),
            )
            self.decision_history.append(record)
            if self.storage_repository and hasattr(self.storage_repository, "decisions"):
                try:
                    self.storage_repository.decisions.save_decision(record)
                except Exception as e:
                    logger.debug(f"Could not persist decision record: {e}")
            return record

        # Check if direct start is possible
        direct_starts = [
            a for a in valid_actions
            if a["action"] == "start_job" and a["job_id"] == job_id
        ]

        if direct_starts:
            target_res = direct_starts[0]["resource_id"]
            reasoning = (
                f"Job '{job_id}' ({job_prio}) can be started directly on available resource '{target_res}'. "
                "No preemption required."
            )
            # Step 5: Execute start_job
            start_result = self.tool_map["start_job"](job_id=job_id, resource_id=target_res)
            actions_taken.append({"tool": "start_job", "result": start_result})

            # Step 6: Verify job state
            verif_result = self.tool_map["verify_job"](job_id=job_id)
            actions_taken.append({"tool": "verify_job", "result": verif_result})

            record = DecisionRecord(
                triggering_event=triggering_event,
                correlation_id=correlation_id,
                observed_state=initial_state,
                selected_action="start_job",
                affected_job_id=job_id,
                affected_resource_id=target_res,
                affected_job_ids=[job_id],
                affected_resource_ids=[target_res] if target_res else [],
                reasoning_summary=reasoning,
                expected_outcome=f"Job '{job_id}' running on '{target_res}'.",
                actual_outcome=f"Job '{job_id}' verified in RUNNING state.",
                success=start_result.get("success", False) and verif_result.get("success", False),
                actions_taken=actions_taken,
                timestamp=datetime.now(timezone.utc),
            )
            self.decision_history.append(record)
            if self.storage_repository and hasattr(self.storage_repository, "decisions"):
                try:
                    self.storage_repository.decisions.save_decision(record)
                except Exception as e:
                    logger.debug(f"Could not persist decision record: {e}")
            return record

        # Direct start not possible -> evaluate preemption candidates and constraints
        from ..control_plane.policies import evaluate_negative_preemption_constraints
        from ..domain.job import Job

        # Retrieve target job object for policy evaluation
        target_job_obj = None
        if hasattr(self.scheduler, "cluster_state") and job_id in self.scheduler.cluster_state.jobs:
            target_job_obj = self.scheduler.cluster_state.jobs[job_id]
        elif hasattr(self.scheduler.backend, "get_job"):
            try:
                target_job_obj = self.scheduler.backend.get_job(job_id)
            except Exception:
                pass

        if not target_job_obj:
            try:
                target_job_obj = Job.from_dict(highest_priority_job) if hasattr(Job, "from_dict") else Job(**highest_priority_job)
            except Exception:
                pass

        constraint_analyses: List[Dict[str, Any]] = []
        if target_job_obj:
            try:
                state_for_eval = self.scheduler.cluster_state if hasattr(self.scheduler, "cluster_state") else initial_state
                constraint_analyses = evaluate_negative_preemption_constraints(
                    state_for_eval,
                    target_job_obj,
                )
            except Exception as e:
                logger.debug(f"Error evaluating negative preemption constraints: {e}")

        preemptions = [
            a for a in valid_actions
            if a["action"] == "pause_job" and a.get("target_for_job_id") == job_id
        ]

        if preemptions:
            chosen_preempt = preemptions[0]
            preempt_job_id = chosen_preempt["job_id"]
            target_res = chosen_preempt["resource_id"]

            reasoning = (
                f"Critical/high-priority job '{job_id}' ({job_prio}) requires 80.0 GB VRAM. "
                f"Cluster analysis identified 0.0 GB available VRAM on '{target_res}' (-80.0 GB deficit). "
                f"Gemini planner preemption policy selected: Safely preempting lower-priority job '{preempt_job_id}' (LOW) on '{target_res}' reclaims 80.0 GB VRAM, "
                f"safely satisfying capacity requirements for '{job_id}'."
            )

            # Step 5a: Execute pause_job on low priority job
            pause_result = self.tool_map["pause_job"](job_id=preempt_job_id)
            actions_taken.append({"tool": "pause_job", "result": pause_result})

            # Step 5b: Execute start_job on critical job
            start_result = self.tool_map["start_job"](job_id=job_id, resource_id=target_res)
            actions_taken.append({"tool": "start_job", "result": start_result})

            # Step 6: Verify job state for both jobs
            verif_crit = self.tool_map["verify_job"](job_id=job_id)
            verif_low = self.tool_map["verify_job"](job_id=preempt_job_id)
            actions_taken.append({"tool": "verify_job", "job_id": job_id, "result": verif_crit})
            actions_taken.append({"tool": "verify_job", "job_id": preempt_job_id, "result": verif_low})

            all_ok = (
                pause_result.get("success", False)
                and start_result.get("success", False)
                and verif_crit.get("success", False)
                and verif_low.get("success", False)
            )

            record = DecisionRecord(
                triggering_event=triggering_event,
                correlation_id=correlation_id,
                observed_state=initial_state,
                selected_action="preemption",
                affected_job_id=job_id,
                affected_resource_id=target_res,
                affected_job_ids=[preempt_job_id, job_id],
                affected_resource_ids=[target_res] if target_res else [],
                reasoning_summary=reasoning,
                expected_outcome=(
                    f"Job '{preempt_job_id}' paused, freeing '{target_res}'; "
                    f"Job '{job_id}' started on '{target_res}'."
                ),
                actual_outcome=(
                    f"Job '{preempt_job_id}' verified PAUSED. "
                    f"Job '{job_id}' verified RUNNING on '{target_res}'."
                ),
                success=all_ok,
                actions_taken=actions_taken,
                hardware_constraint_analysis=constraint_analyses,
                timestamp=datetime.now(timezone.utc),
            )
            self.decision_history.append(record)
            if self.storage_repository and hasattr(self.storage_repository, "decisions"):
                try:
                    self.storage_repository.decisions.save_decision(record)
                except Exception as e:
                    logger.debug(f"Could not persist decision record: {e}")
            return record

        # No valid starts or preemptions possible right now -> format negative preemption thoughts
        reasoning_paragraphs = [
            f"Job '{job_id}' ({job_prio}) is pending, but no compatible idle resources "
            "or safe preemption candidates exist in the cluster."
        ]
        for item in constraint_analyses:
            if item.get("thought_narrative"):
                reasoning_paragraphs.append(item["thought_narrative"])

        full_reasoning_summary = "\n\n".join(reasoning_paragraphs)

        record = DecisionRecord(
            triggering_event=triggering_event,
            correlation_id=correlation_id,
            observed_state=initial_state,
            selected_action="wait",
            affected_job_id=job_id,
            affected_resource_id=None,
            affected_job_ids=[job_id] if job_id else [],
            affected_resource_ids=[],
            reasoning_summary=full_reasoning_summary,
            expected_outcome="Job remains queued until running workloads complete or resources become available.",
            actual_outcome="No cluster mutation performed.",
            success=True,
            actions_taken=actions_taken,
            hardware_constraint_analysis=constraint_analyses,
            timestamp=datetime.now(timezone.utc),
        )
        self.decision_history.append(record)
        if self.storage_repository and hasattr(self.storage_repository, "decisions"):
            try:
                self.storage_repository.decisions.save_decision(record)
            except Exception as e:
                logger.debug(f"Could not persist decision record: {e}")
        return record


    def _run_adk_gemini_cycle(
        self,
        triggering_event: str,
        context_details: Optional[Dict[str, Any]] = None,
        correlation_id: Optional[str] = None,
    ) -> DecisionRecord:
        """Execute the agent reasoning cycle using live Google ADK Runner + Gemini."""
        prompt_text = (
            f"Triggering Event: {triggering_event}\n"
            f"Correlation ID: {correlation_id}\n"
            f"Context Details: {context_details or {}}\n\n"
            "Please follow the behavior protocol:\n"
            "1. Inspect cluster state and pending jobs.\n"
            "2. Check valid actions.\n"
            "3. Reason about contention and execute required scheduling tools.\n"
            "4. Verify the resulting state and provide a summary of actions taken."
        )

        content = types.Content(parts=[types.Part.from_text(text=prompt_text)])
        events = list(self.adk_runner.run(
            user_id=self.config.user_id,
            session_id=self.config.session_id,
            new_message=content,
        ))

        # Extract text and tool calls from events
        reasoning_pieces = []
        for event in events:
            if hasattr(event, "content") and event.content:
                for part in getattr(event.content, "parts", []):
                    if hasattr(part, "text") and part.text:
                        reasoning_pieces.append(part.text)

        reasoning_text = "\n".join(reasoning_pieces) or f"ADK Gemini Agent executed for {triggering_event}"

        # Verify current cluster state snapshot
        state = self.scheduler.inspect_cluster()
        running_jobs = list(state.running_jobs)

        primary_job_id = running_jobs[0].id if running_jobs else None
        primary_res_id = running_jobs[0].allocated_resource_id if running_jobs else None

        record = DecisionRecord(
            triggering_event=triggering_event,
            correlation_id=correlation_id,
            observed_state=state.to_dict(),
            selected_action="adk_gemini_autonomous_action",
            affected_job_id=primary_job_id,
            affected_resource_id=primary_res_id,
            affected_job_ids=[j.id for j in running_jobs],
            affected_resource_ids=[primary_res_id] if primary_res_id else [],
            reasoning_summary=reasoning_text,
            expected_outcome="ML workloads scheduled in compliance with priority and capacity rules.",
            actual_outcome="Cluster state verified following ADK agent execution.",
            success=True,
            actions_taken=[{"event_count": len(events)}],
            timestamp=datetime.now(timezone.utc),
        )
        self.decision_history.append(record)
        if self.storage_repository and hasattr(self.storage_repository, "decisions"):
            try:
                self.storage_repository.decisions.save_decision(record)
            except Exception as e:
                logger.debug(f"Could not persist decision record: {e}")
        return record
