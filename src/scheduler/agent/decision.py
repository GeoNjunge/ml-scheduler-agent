"""Structured DecisionRecord domain model capturing agent reasoning and tool executions."""

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
import uuid
from pydantic import BaseModel, Field, model_validator


class DecisionRecord(BaseModel):
    """Structured decision log capturing the agent's autonomous reasoning,

    triggering events, tool calls, and verified post-execution outcomes.
    """

    decision_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="Globally unique UUID for this decision record.",
    )
    correlation_id: Optional[str] = Field(
        default=None,
        description="UUID string tracing execution through the entire asynchronous pipeline.",
    )
    triggering_event: str = Field(
        ...,
        description="The event or condition that triggered agent execution (e.g., CRITICAL_JOB_SUBMITTED).",
    )
    observed_state: Dict[str, Any] = Field(
        default_factory=dict,
        description="Snapshot or summary of the cluster state observed during initial inspection.",
    )
    observed_state_summary: Dict[str, Any] = Field(
        default_factory=dict,
        description="Structured key metrics summary of the cluster during inspection.",
    )
    selected_action: str = Field(
        ...,
        description="The primary action chosen by the agent (e.g., preemption, direct_start, pause_job, start_job).",
    )
    affected_job_id: Optional[str] = Field(
        default=None,
        description="ID of the primary job affected or scheduled.",
    )
    affected_resource_id: Optional[str] = Field(
        default=None,
        description="ID of the compute resource allocated or freed.",
    )
    affected_job_ids: List[str] = Field(
        default_factory=list,
        description="List of all job IDs affected by this decision cycle.",
    )
    affected_resource_ids: List[str] = Field(
        default_factory=list,
        description="List of all resource IDs affected by this decision cycle.",
    )
    reasoning_summary: str = Field(
        ...,
        description="Autonomous step-by-step reasoning explaining why this action was selected.",
    )
    expected_outcome: str = Field(
        ...,
        description="Expected cluster state outcome after action execution.",
    )
    actual_outcome: str = Field(
        ...,
        description="Observed cluster state and verification result after action execution.",
    )
    success: bool = Field(
        ...,
        description="Whether the entire autonomous decision and execution workflow completed successfully.",
    )
    actions_taken: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="List of individual tool actions executed during the reasoning cycle.",
    )
    hardware_constraint_analysis: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Detailed evaluations of candidate nodes and explicit hardware constraint violations.",
    )
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="Timestamp when the decision record was finalized.",
    )


    @model_validator(mode="before")
    @classmethod
    def handle_aliases(cls, data: Any) -> Any:
        """Handle field aliases for Firestore and SSOT audit log schema compatibility."""
        if isinstance(data, dict):
            # Alias action -> selected_action
            if "action" in data and "selected_action" not in data:
                data["selected_action"] = data["action"]
            elif "selected_action" in data and "action" not in data:
                data["action"] = data["selected_action"]

            # Alias rationale -> reasoning_summary
            if "rationale" in data and "reasoning_summary" not in data:
                data["reasoning_summary"] = data["rationale"]
            elif "reasoning_summary" in data and "rationale" not in data:
                data["rationale"] = data["reasoning_summary"]

            # Alias trigger -> triggering_event
            if "trigger" in data and "triggering_event" not in data:
                data["triggering_event"] = data["trigger"]
            elif "triggering_event" in data and "trigger" not in data:
                data["trigger"] = data["triggering_event"]

            # Parse string timestamp if present
            if "timestamp" in data and isinstance(data["timestamp"], str):
                try:
                    data["timestamp"] = datetime.fromisoformat(data["timestamp"])
                except Exception:
                    pass
        return data

    @property
    def action(self) -> str:
        """Alias for selected_action."""
        return self.selected_action

    @property
    def rationale(self) -> str:
        """Alias for reasoning_summary."""
        return self.reasoning_summary

    @property
    def trigger(self) -> str:
        """Alias for triggering_event."""
        return self.triggering_event

    def model_post_init(self, __context: Any) -> None:
        """Auto-populate affected ID lists and observed summary if not explicitly provided."""
        if self.affected_job_id and self.affected_job_id not in self.affected_job_ids:
            self.affected_job_ids.append(self.affected_job_id)
        if self.affected_resource_id and self.affected_resource_id not in self.affected_resource_ids:
            self.affected_resource_ids.append(self.affected_resource_id)
        if not self.observed_state_summary and self.observed_state:
            # Generate compact summary
            nodes = self.observed_state.get("resources", {})
            jobs = self.observed_state.get("jobs", {})
            self.observed_state_summary = {
                "total_nodes": len(nodes),
                "total_jobs": len(jobs),
            }

    def to_dict(self) -> Dict[str, Any]:
        """Convert decision record to a serialized dictionary with SSOT field aliases."""
        d = self.model_dump()
        d["timestamp"] = self.timestamp.isoformat()
        d["action"] = self.selected_action
        d["rationale"] = self.reasoning_summary
        d["trigger"] = self.triggering_event
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DecisionRecord":
        """Construct DecisionRecord from dictionary."""
        return cls(**data)
