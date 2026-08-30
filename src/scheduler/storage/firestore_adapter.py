"""Google Cloud Firestore repository adapters for persistent cluster state and audit logs."""

from datetime import datetime, timezone
import logging
from typing import Any, Dict, List, Optional, Set, Union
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

logger = logging.getLogger(__name__)

SENSITIVE_KEY_PATTERNS: Set[str] = {
    "key",
    "secret",
    "token",
    "password",
    "auth",
    "credential",
    "api_key",
    "gemini_api_key",
    "google_api_key",
}


def sanitize_payload(obj: Any) -> Any:
    """Recursively strip sensitive credentials, API keys, and passwords from documents."""
    if isinstance(obj, dict):
        cleaned = {}
        for k, v in obj.items():
            lower_k = str(k).lower()
            if any(pattern in lower_k for pattern in SENSITIVE_KEY_PATTERNS):
                continue
            cleaned[k] = sanitize_payload(v)
        return cleaned
    elif isinstance(obj, list):
        return [sanitize_payload(item) for item in obj]
    elif isinstance(obj, datetime):
        return obj.isoformat()
    return obj


class FirestoreJobRepository(JobRepository):
    """Google Cloud Firestore adapter for Job entities (/jobs/{job_id})."""

    def __init__(self, client: Any, collection_name: str = "jobs") -> None:
        self.client = client
        self.collection_name = collection_name

    def save_job(self, job: Union[Job, Dict[str, Any]]) -> str:
        if self.client is None:
            raise RuntimeError("Firestore client is not initialized.")
        job_dict = job.to_dict() if isinstance(job, Job) else dict(job)
        job_id = str(job_dict.get("id"))
        clean_data = sanitize_payload(job_dict)
        self.client.collection(self.collection_name).document(job_id).set(clean_data)
        return job_id

    def get_job(self, job_id: str) -> Optional[Job]:
        if self.client is None:
            raise RuntimeError("Firestore client is not initialized.")
        doc = self.client.collection(self.collection_name).document(job_id).get()
        if not doc.exists:
            return None
        data = doc.to_dict()
        return Job.from_dict(data)

    def list_jobs(
        self,
        status: Optional[str] = None,
        priority: Optional[str] = None,
    ) -> List[Job]:
        if self.client is None:
            raise RuntimeError("Firestore client is not initialized.")
        query = self.client.collection(self.collection_name)
        if status:
            val = status.value if hasattr(status, "value") else str(status)
            query = query.where("status", "==", val)
        if priority:
            val = priority.name if hasattr(priority, "name") else str(priority)
            query = query.where("priority", "==", val)
        docs = query.stream()
        return [Job.from_dict(d.to_dict()) for d in docs]

    def delete_job(self, job_id: str) -> bool:
        if self.client is None:
            raise RuntimeError("Firestore client is not initialized.")
        doc_ref = self.client.collection(self.collection_name).document(job_id)
        if doc_ref.get().exists:
            doc_ref.delete()
            return True
        return False


class FirestoreResourceRepository(ResourceRepository):
    """Google Cloud Firestore adapter for ComputeResource entities (/resources/{resource_id})."""

    def __init__(self, client: Any, collection_name: str = "resources") -> None:
        self.client = client
        self.collection_name = collection_name

    def save_resource(self, resource: Union[ComputeResource, Dict[str, Any]]) -> str:
        if self.client is None:
            raise RuntimeError("Firestore client is not initialized.")
        res_dict = resource.to_dict() if isinstance(resource, ComputeResource) else dict(resource)
        res_id = str(res_dict.get("id"))
        clean_data = sanitize_payload(res_dict)
        self.client.collection(self.collection_name).document(res_id).set(clean_data)
        return res_id

    def get_resource(self, resource_id: str) -> Optional[ComputeResource]:
        if self.client is None:
            raise RuntimeError("Firestore client is not initialized.")
        doc = self.client.collection(self.collection_name).document(resource_id).get()
        if not doc.exists:
            return None
        data = doc.to_dict()
        return ComputeResource.from_dict(data)

    def list_resources(
        self,
        resource_type: Optional[str] = None,
        status: Optional[str] = None,
    ) -> List[ComputeResource]:
        if self.client is None:
            raise RuntimeError("Firestore client is not initialized.")
        query = self.client.collection(self.collection_name)
        if resource_type:
            val = resource_type.value if hasattr(resource_type, "value") else str(resource_type)
            query = query.where("resource_type", "==", val)
        if status:
            val = status.value if hasattr(status, "value") else str(status)
            query = query.where("status", "==", val)
        docs = query.stream()
        return [ComputeResource.from_dict(d.to_dict()) for d in docs]

    def delete_resource(self, resource_id: str) -> bool:
        if self.client is None:
            raise RuntimeError("Firestore client is not initialized.")
        doc_ref = self.client.collection(self.collection_name).document(resource_id)
        if doc_ref.get().exists:
            doc_ref.delete()
            return True
        return False


class FirestoreEventRepository(EventRepository):
    """Google Cloud Firestore adapter for event audit trail (/events/{event_id})."""

    def __init__(self, client: Any, collection_name: str = "events") -> None:
        self.client = client
        self.collection_name = collection_name

    def save_event(self, event: Union[AsyncEvent, Event, Dict[str, Any]]) -> str:
        if self.client is None:
            raise RuntimeError("Firestore client is not initialized.")
        if isinstance(event, (AsyncEvent, Event)):
            data = event.to_dict()
            event_id = str(getattr(event, "event_id", None) or getattr(event, "id", None) or uuid.uuid4())
        elif isinstance(event, dict):
            data = dict(event)
            event_id = str(data.get("event_id") or data.get("id") or uuid.uuid4())
        else:
            raise ValueError(f"Unsupported event type: {type(event).__name__}")

        data["event_id"] = event_id
        clean_data = sanitize_payload(data)
        self.client.collection(self.collection_name).document(event_id).set(clean_data)
        return event_id

    def get_event(self, event_id: str) -> Optional[Dict[str, Any]]:
        if self.client is None:
            raise RuntimeError("Firestore client is not initialized.")
        doc = self.client.collection(self.collection_name).document(event_id).get()
        if not doc.exists:
            return None
        return doc.to_dict()

    def list_events(
        self,
        event_type: Optional[str] = None,
        correlation_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        if self.client is None:
            raise RuntimeError("Firestore client is not initialized.")
        query = self.client.collection(self.collection_name)
        if event_type:
            query = query.where("event_type", "==", event_type)
        if correlation_id:
            query = query.where("correlation_id", "==", correlation_id)
        docs = query.stream()
        return [d.to_dict() for d in docs]


class FirestoreDecisionRepository(DecisionRepository):
    """Google Cloud Firestore adapter for decision audit trail (/decisions/{decision_id})."""

    def __init__(self, client: Any, collection_name: str = "decisions") -> None:
        self.client = client
        self.collection_name = collection_name

    def save_decision(self, decision: Union[DecisionRecord, Dict[str, Any]]) -> str:
        if self.client is None:
            raise RuntimeError("Firestore client is not initialized.")
        if isinstance(decision, DecisionRecord):
            data = decision.to_dict()
            decision_id = decision.decision_id
        elif isinstance(decision, dict):
            data = dict(decision)
            decision_id = str(data.get("decision_id") or uuid.uuid4())
            data["decision_id"] = decision_id
        else:
            raise ValueError(f"Unsupported decision type: {type(decision).__name__}")

        clean_data = sanitize_payload(data)
        self.client.collection(self.collection_name).document(decision_id).set(clean_data)
        return decision_id

    def get_decision(self, decision_id: str) -> Optional[DecisionRecord]:
        if self.client is None:
            raise RuntimeError("Firestore client is not initialized.")
        doc = self.client.collection(self.collection_name).document(decision_id).get()
        if not doc.exists:
            return None
        return DecisionRecord.from_dict(doc.to_dict())

    def get_job_decisions(self, job_id: str) -> List[DecisionRecord]:
        if self.client is None:
            raise RuntimeError("Firestore client is not initialized.")
        query = self.client.collection(self.collection_name).where("affected_job_ids", "array_contains", job_id)
        docs = query.stream()
        return [DecisionRecord.from_dict(d.to_dict()) for d in docs]

    def list_decisions(
        self,
        correlation_id: Optional[str] = None,
    ) -> List[DecisionRecord]:
        if self.client is None:
            raise RuntimeError("Firestore client is not initialized.")
        query = self.client.collection(self.collection_name)
        if correlation_id:
            query = query.where("correlation_id", "==", correlation_id)
        docs = query.stream()
        return [DecisionRecord.from_dict(d.to_dict()) for d in docs]


class FirestoreExecutionRepository(ExecutionRepository):
    """Google Cloud Firestore adapter for workload history (/executions/{execution_id})."""

    def __init__(self, client: Any, collection_name: str = "executions") -> None:
        self.client = client
        self.collection_name = collection_name

    def save_execution(self, record: Union[JobExecutionRecord, Dict[str, Any]]) -> str:
        if self.client is None:
            raise RuntimeError("Firestore client is not initialized.")
        data = record.to_dict() if isinstance(record, JobExecutionRecord) else dict(record)
        exec_id = str(data.get("id") or uuid.uuid4())
        data["id"] = exec_id
        clean_data = sanitize_payload(data)
        self.client.collection(self.collection_name).document(exec_id).set(clean_data)
        return exec_id

    def get_execution(self, execution_id: str) -> Optional[JobExecutionRecord]:
        if self.client is None:
            raise RuntimeError("Firestore client is not initialized.")
        doc = self.client.collection(self.collection_name).document(execution_id).get()
        if not doc.exists:
            return None
        return JobExecutionRecord(**doc.to_dict())

    def get_job_history(self, job_id: Optional[str] = None) -> List[JobExecutionRecord]:
        if self.client is None:
            raise RuntimeError("Firestore client is not initialized.")
        query = self.client.collection(self.collection_name)
        if job_id:
            query = query.where("job_id", "==", job_id)
        docs = query.stream()
        return [JobExecutionRecord(**d.to_dict()) for d in docs]


class FirestoreStorageRepository(StorageRepository):
    """Unified composite Google Cloud Firestore storage repository."""

    def __init__(self, project_id: Optional[str] = None, database: Optional[str] = None) -> None:
        try:
            from google.cloud import firestore
            self.client = firestore.Client(project=project_id, database=database)
        except Exception as e:
            logger.warning(
                f"Firestore client initialization failed: {str(e)}. "
                "Calls will raise RuntimeError if invoked without GCP credentials."
            )
            self.client = None

        self.jobs = FirestoreJobRepository(self.client)
        self.resources = FirestoreResourceRepository(self.client)
        self.events = FirestoreEventRepository(self.client)
        self.decisions = FirestoreDecisionRepository(self.client)
        self.executions = FirestoreExecutionRepository(self.client)
