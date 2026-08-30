"""In-memory repository adapters for deterministic local testing and zero-cloud operation."""

from copy import deepcopy
from typing import Any, Dict, List, Optional, Union
import uuid

from ..agent.decision import DecisionRecord
from ..domain.enums import JobPriority, JobStatus, ResourceStatus, ResourceType
from ..domain.events import Event
from ..domain.history import JobExecutionRecord
from ..domain.job import Job
from ..domain.resource import ComputeResource
from ..events.models import AsyncEvent
from .interfaces import (
    DecisionRepository,
    EventRepository,
    ExecutionRepository,
    JobRepository,
    ResourceRepository,
    StorageRepository,
)


class InMemoryJobRepository(JobRepository):
    """In-memory storage for Job entities."""

    def __init__(self) -> None:
        self._jobs: Dict[str, Job] = {}

    def save_job(self, job: Union[Job, Dict[str, Any]]) -> str:
        if isinstance(job, dict):
            job_obj = Job.from_dict(job)
        else:
            job_obj = job
        self._jobs[job_obj.id] = job_obj
        return job_obj.id

    def get_job(self, job_id: str) -> Optional[Job]:
        return self._jobs.get(job_id)

    def list_jobs(
        self,
        status: Optional[str] = None,
        priority: Optional[str] = None,
    ) -> List[Job]:
        result = list(self._jobs.values())
        if status:
            target_status = JobStatus(status) if isinstance(status, str) else status
            result = [j for j in result if j.status == target_status]
        if priority:
            target_prio = JobPriority.from_value(priority) if isinstance(priority, (str, int)) else priority
            result = [j for j in result if j.priority == target_prio]
        return result

    def delete_job(self, job_id: str) -> bool:
        return self._jobs.pop(job_id, None) is not None

    def clear(self) -> None:
        self._jobs.clear()


class InMemoryResourceRepository(ResourceRepository):
    """In-memory storage for ComputeResource entities."""

    def __init__(self) -> None:
        self._resources: Dict[str, ComputeResource] = {}

    def save_resource(self, resource: Union[ComputeResource, Dict[str, Any]]) -> str:
        if isinstance(resource, dict):
            res_obj = ComputeResource.from_dict(resource)
        else:
            res_obj = resource
        self._resources[res_obj.id] = res_obj
        return res_obj.id

    def get_resource(self, resource_id: str) -> Optional[ComputeResource]:
        return self._resources.get(resource_id)

    def list_resources(
        self,
        resource_type: Optional[str] = None,
        status: Optional[str] = None,
    ) -> List[ComputeResource]:
        result = list(self._resources.values())
        if resource_type:
            target_type = ResourceType.from_value(resource_type) if isinstance(resource_type, str) else resource_type
            result = [r for r in result if r.resource_type == target_type]
        if status:
            target_status = ResourceStatus(status) if isinstance(status, str) else status
            result = [r for r in result if r.status == target_status]
        return result

    def delete_resource(self, resource_id: str) -> bool:
        return self._resources.pop(resource_id, None) is not None

    def clear(self) -> None:
        self._resources.clear()


class InMemoryEventRepository(EventRepository):
    """In-memory audit log for cluster events."""

    def __init__(self) -> None:
        self._events: Dict[str, Dict[str, Any]] = {}

    def save_event(self, event: Union[AsyncEvent, Event, Dict[str, Any]]) -> str:
        if isinstance(event, AsyncEvent):
            data = event.to_dict()
            event_id = event.event_id
        elif isinstance(event, Event):
            data = event.to_dict()
            event_id = event.id
        elif isinstance(event, dict):
            data = deepcopy(event)
            event_id = str(data.get("event_id") or data.get("id") or uuid.uuid4())
            data["event_id"] = event_id
        else:
            raise ValueError(f"Unsupported event type: {type(event).__name__}")

        self._events[event_id] = data
        return event_id

    def get_event(self, event_id: str) -> Optional[Dict[str, Any]]:
        return self._events.get(event_id)

    def list_events(
        self,
        event_type: Optional[str] = None,
        correlation_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        result = list(self._events.values())
        if event_type:
            result = [e for e in result if e.get("event_type") == event_type]
        if correlation_id:
            result = [e for e in result if e.get("correlation_id") == correlation_id]
        return result

    def clear(self) -> None:
        self._events.clear()


class InMemoryDecisionRepository(DecisionRepository):
    """In-memory audit repository for agent decision records."""

    def __init__(self) -> None:
        self._decisions: Dict[str, DecisionRecord] = {}

    def save_decision(self, decision: Union[DecisionRecord, Dict[str, Any]]) -> str:
        if isinstance(decision, dict):
            rec = DecisionRecord.from_dict(decision)
        else:
            rec = decision
        self._decisions[rec.decision_id] = rec
        return rec.decision_id

    def get_decision(self, decision_id: str) -> Optional[DecisionRecord]:
        return self._decisions.get(decision_id)

    def get_job_decisions(self, job_id: str) -> List[DecisionRecord]:
        return [
            d for d in self._decisions.values()
            if job_id in d.affected_job_ids or d.affected_job_id == job_id
        ]

    def list_decisions(
        self,
        correlation_id: Optional[str] = None,
    ) -> List[DecisionRecord]:
        result = list(self._decisions.values())
        if correlation_id:
            result = [d for d in result if d.correlation_id == correlation_id]
        return result

    def clear(self) -> None:
        self._decisions.clear()


class InMemoryExecutionRepository(ExecutionRepository):
    """In-memory repository for workload execution records."""

    def __init__(self) -> None:
        self._executions: Dict[str, JobExecutionRecord] = {}

    def save_execution(self, record: Union[JobExecutionRecord, Dict[str, Any]]) -> str:
        if isinstance(record, dict):
            rec = JobExecutionRecord(**record)
            exec_id = str(record.get("id") or f"{rec.job_id}-{uuid.uuid4()}")
        else:
            rec = record
            exec_id = getattr(rec, "id", None) or f"{rec.job_id}-{uuid.uuid4()}"
        self._executions[exec_id] = rec
        return exec_id

    def get_execution(self, execution_id: str) -> Optional[JobExecutionRecord]:
        return self._executions.get(execution_id)

    def get_job_history(self, job_id: Optional[str] = None) -> List[JobExecutionRecord]:
        result = list(self._executions.values())
        if job_id:
            result = [e for e in result if e.job_id == job_id]
        return result

    def clear(self) -> None:
        self._executions.clear()


class InMemoryStorageRepository(StorageRepository):
    """Unified composite in-memory storage repository."""

    def __init__(self) -> None:
        self.jobs = InMemoryJobRepository()
        self.resources = InMemoryResourceRepository()
        self.events = InMemoryEventRepository()
        self.decisions = InMemoryDecisionRepository()
        self.executions = InMemoryExecutionRepository()

    def clear_all(self) -> None:
        """Clear all in-memory collections."""
        self.jobs.clear()
        self.resources.clear()
        self.events.clear()
        self.decisions.clear()
        self.executions.clear()
