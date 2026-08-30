"""Asynchronous Pub/Sub Event Data Models and Serialization."""

from datetime import datetime, timezone
from enum import Enum
import json
from typing import Any, Dict, Optional, Union
import uuid
from pydantic import BaseModel, Field


class AsyncEventType(str, Enum):
    """Supported asynchronous event types for ML workload scheduling."""

    JOB_SUBMITTED = "JOB_SUBMITTED"
    JOB_FAILED = "JOB_FAILED"
    RESOURCE_SPIKE = "RESOURCE_SPIKE"
    DEADLINE_APPROACHING = "DEADLINE_APPROACHING"
    JOB_COMPLETED = "JOB_COMPLETED"
    RESOURCE_FREED = "RESOURCE_FREED"


class AsyncEvent(BaseModel):
    """Typed asynchronous event model for Pub/Sub messaging."""

    event_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="Globally unique UUID for this event message.",
    )
    event_type: AsyncEventType = Field(
        ...,
        description="The category of cluster or workload event.",
    )
    correlation_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="UUID string tracing this execution cycle across async subsystems.",
    )
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="ISO 8601 UTC timestamp of event creation.",
    )
    payload: Dict[str, Any] = Field(
        default_factory=dict,
        description="Contextual payload containing job_id, resource_id, priority, etc.",
    )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize event to a dictionary."""
        return {
            "event_id": self.event_id,
            "event_type": self.event_type.value,
            "correlation_id": self.correlation_id,
            "timestamp": self.timestamp,
            "payload": self.payload,
        }

    def to_json(self) -> str:
        """Serialize event to a JSON string."""
        return json.dumps(self.to_dict())

    def to_bytes(self) -> bytes:
        """Serialize event to UTF-8 bytes for Pub/Sub wire format."""
        return self.to_json().encode("utf-8")

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AsyncEvent":
        """Construct an AsyncEvent from a dictionary with validation."""
        if not isinstance(data, dict):
            raise ValueError(f"Expected dictionary for AsyncEvent, got {type(data).__name__}")

        raw_type = data.get("event_type")
        if not raw_type:
            raise ValueError("Event dictionary missing required 'event_type' field")

        try:
            event_type = AsyncEventType(raw_type) if isinstance(raw_type, str) else raw_type
        except ValueError:
            raise ValueError(f"Invalid event_type '{raw_type}'. Supported: {[e.value for e in AsyncEventType]}")

        return cls(
            event_id=str(data.get("event_id") or uuid.uuid4()),
            event_type=event_type,
            correlation_id=str(data.get("correlation_id") or uuid.uuid4()),
            timestamp=str(data.get("timestamp") or datetime.now(timezone.utc).isoformat()),
            payload=dict(data.get("payload") or {}),
        )

    @classmethod
    def from_json(cls, json_str: str) -> "AsyncEvent":
        """Construct an AsyncEvent from a JSON string."""
        try:
            data = json.loads(json_str)
        except Exception as e:
            raise ValueError(f"Malformed JSON for AsyncEvent: {str(e)}")
        return cls.from_dict(data)

    @classmethod
    def from_bytes(cls, data_bytes: bytes) -> "AsyncEvent":
        """Construct an AsyncEvent from UTF-8 bytes."""
        try:
            decoded = data_bytes.decode("utf-8")
        except Exception as e:
            raise ValueError(f"Could not decode bytes as UTF-8: {str(e)}")
        return cls.from_json(decoded)
