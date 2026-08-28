"""Controlled service layer for Cloud Workflows orchestration."""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Union

from .models import WorkflowExecutionResult, WorkflowName
from .workflow_adapter import WorkflowAdapter

logger = logging.getLogger(__name__)


class WorkflowService:
    """Controlled service interface for initiating and managing multi-step workflow pipelines.

    Enforces strict security validation ensuring only pre-approved, typed workflow definitions
    can be orchestrated by external actors or the autonomous agent.
    """

    def __init__(
        self,
        adapter: Optional[WorkflowAdapter] = None,
        workflow_adapter: Optional[WorkflowAdapter] = None,
    ) -> None:
        resolved = adapter or workflow_adapter
        if resolved is None:
            raise ValueError("WorkflowService requires an adapter or workflow_adapter instance.")
        self.adapter = resolved

    def run_workflow(
        self,
        workflow_name: Union[WorkflowName, str],
        execution_params: Optional[Dict[str, Any]] = None,
    ) -> WorkflowExecutionResult:
        """Run a pre-approved workflow pipeline with parameter validation and correlation tracking."""
        params = execution_params or {}

        # Security Invariant: Validate workflow name against pre-approved enum
        try:
            if isinstance(workflow_name, str):
                w_enum = WorkflowName(workflow_name)
            else:
                w_enum = workflow_name
        except ValueError:
            valid_names = [w.value for w in WorkflowName]
            err_msg = f"Security Violation: Rejected unauthorized workflow '{workflow_name}'. Permitted: {valid_names}"
            logger.error(err_msg)
            raise ValueError(err_msg)

        logger.info(f"Initiating workflow '{w_enum.value}' with correlation_id={params.get('correlation_id')}")
        return self.adapter.execute_workflow(w_enum, params)
