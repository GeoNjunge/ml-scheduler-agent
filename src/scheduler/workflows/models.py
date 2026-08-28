"""Domain models and data schemas for Cloud Workflows orchestration."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional
import uuid
from pydantic import BaseModel, Field

from ..agent.decision import DecisionRecord


class WorkflowName(str, Enum):
    """Pre-approved, typed workflow identifiers supported by the orchestration engine."""

    MULTI_STEP_RESCHEDULE = "multi_step_reschedule"
    FAILURE_RECOVERY = "failure_recovery"


class WorkflowStepRecord(BaseModel):
    """Execution log for an individual step in a multi-step workflow pipeline."""

    step_number: int
    step_name: str
    status: str = Field(..., description="'SUCCESS', 'FAILED', or 'SKIPPED'")
    output: Dict[str, Any] = Field(default_factory=dict)
    error: Optional[str] = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    def to_dict(self) -> Dict[str, Any]:
        d = self.model_dump()
        d["timestamp"] = self.timestamp.isoformat()
        return d


class WorkflowExecutionResult(BaseModel):
    """Aggregate result from an end-to-end workflow execution."""

    execution_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    workflow_name: str
    correlation_id: str
    success: bool
    status: str = Field(..., description="'SUCCESS' or 'FAILED'")
    steps: List[WorkflowStepRecord] = Field(default_factory=list)
    error: Optional[str] = None
    decision_record: Optional[DecisionRecord] = None
    outputs: Dict[str, Any] = Field(default_factory=dict)
    started_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    completed_at: Optional[datetime] = None

    def to_dict(self) -> Dict[str, Any]:
        d = self.model_dump()
        d["started_at"] = self.started_at.isoformat()
        if self.completed_at:
            d["completed_at"] = self.completed_at.isoformat()
        return d
