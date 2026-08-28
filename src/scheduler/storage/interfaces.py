"""Repository Pattern Interfaces for Persistent State and Audit Storage."""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Union

from ..agent.decision import DecisionRecord
from ..domain.events import Event
from ..domain.history import JobExecutionRecord
from ..domain.job import Job
from ..domain.resource import ComputeResource
from ..events.models import AsyncEvent


class JobRepository(ABC):
    """Abstract interface for job persistence."""

    @abstractmethod
    def save_job(self, job: Union[Job, Dict[str, Any]]) -> str:
        """Persist or update a job. Returns job_id."""
        pass

    @abstractmethod
    def get_job(self, job_id: str) -> Optional[Job]:
        """Retrieve a job by ID."""
        pass

    @abstractmethod
    def list_jobs(
        self,
        status: Optional[str] = None,
        priority: Optional[str] = None,
    ) -> List[Job]:
        """List jobs matching optional filters."""
        pass

    @abstractmethod
    def delete_job(self, job_id: str) -> bool:
        """Remove a job by ID."""
        pass


class ResourceRepository(ABC):
    """Abstract interface for compute resource persistence."""

    @abstractmethod
    def save_resource(self, resource: Union[ComputeResource, Dict[str, Any]]) -> str:
        """Persist or update a compute resource. Returns resource_id."""
        pass

    @abstractmethod
    def get_resource(self, resource_id: str) -> Optional[ComputeResource]:
        """Retrieve a resource by ID."""
        pass

    @abstractmethod
    def list_resources(
        self,
        resource_type: Optional[str] = None,
        status: Optional[str] = None,
    ) -> List[ComputeResource]:
        """List resources matching optional filters."""
        pass

    @abstractmethod
    def delete_resource(self, resource_id: str) -> bool:
        """Remove a resource by ID."""
        pass


class EventRepository(ABC):
    """Abstract interface for event audit logging."""

    @abstractmethod
    def save_event(self, event: Union[AsyncEvent, Event, Dict[str, Any]]) -> str:
        """Persist an incoming or system event. Returns event_id."""
        pass

    @abstractmethod
    def get_event(self, event_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve a logged event by ID."""
        pass

    @abstractmethod
    def list_events(
        self,
        event_type: Optional[str] = None,
        correlation_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """List logged events matching optional filters."""
        pass


class DecisionRepository(ABC):
    """Abstract interface for autonomous agent decision audit records."""

    @abstractmethod
    def save_decision(self, decision: Union[DecisionRecord, Dict[str, Any]]) -> str:
        """Persist an agent decision record. Returns decision_id."""
        pass

    @abstractmethod
    def get_decision(self, decision_id: str) -> Optional[DecisionRecord]:
        """Retrieve an agent decision record by ID."""
        pass

    @abstractmethod
    def get_job_decisions(self, job_id: str) -> List[DecisionRecord]:
        """Retrieve all decision records affecting a specific job."""
        pass

    @abstractmethod
    def list_decisions(
        self,
        correlation_id: Optional[str] = None,
    ) -> List[DecisionRecord]:
        """List all agent decision records, optionally filtered by correlation_id."""
        pass


class ExecutionRepository(ABC):
    """Abstract interface for workload execution history and performance metrics."""

    @abstractmethod
    def save_execution(self, record: Union[JobExecutionRecord, Dict[str, Any]]) -> str:
        """Persist a completed job execution record. Returns execution_id."""
        pass

    @abstractmethod
    def get_execution(self, execution_id: str) -> Optional[JobExecutionRecord]:
        """Retrieve a specific execution record."""
        pass

    @abstractmethod
    def get_job_history(self, job_id: Optional[str] = None) -> List[JobExecutionRecord]:
        """Retrieve historical execution records for a job or all workloads."""
        pass


class StorageRepository(ABC):
    """Composite repository bundle providing unified access to all storage subsystems."""

    jobs: JobRepository
    resources: ResourceRepository
    events: EventRepository
    decisions: DecisionRepository
    executions: ExecutionRepository
