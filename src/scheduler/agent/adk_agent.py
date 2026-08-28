"""Google ADK Agent factory and wrapper for ML Workload Scheduling."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional
from google.adk import Agent

from ..control_plane.scheduler import DeterministicScheduler
from .config import AgentConfig
from .prompts import AGENT_SYSTEM_INSTRUCTION
from .tools import create_scheduler_tools

if TYPE_CHECKING:
    from ..storage.interfaces import StorageRepository
    from ..workflows.workflow_adapter import WorkflowAdapter


def create_adk_agent(
    scheduler: DeterministicScheduler,
    config: Optional[AgentConfig] = None,
    storage_repository: Optional[Any] = None,
    workflow_adapter: Optional[Any] = None,
) -> Agent:
    """Create a configured Google ADK Agent bound to a DeterministicScheduler."""
    cfg = config or AgentConfig.from_env()
    tools = create_scheduler_tools(
        scheduler=scheduler,
        storage_repository=storage_repository,
        workflow_adapter=workflow_adapter,
    )

    return Agent(
        name="ml_scheduling_agent",
        description="Autonomous ML workload scheduler and safety authority agent.",
        instruction=AGENT_SYSTEM_INSTRUCTION,
        model=cfg.model_name,
        tools=tools,
    )
