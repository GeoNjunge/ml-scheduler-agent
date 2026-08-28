"""Event domain models for cluster events."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, Optional
import uuid

from .enums import EventType


@dataclass
class Event:
    """Represents an observable system event within the scheduler."""

    id: str
    event_type: EventType
    timestamp: datetime
    job_id: Optional[str] = None
    resource_id: Optional[str] = None
    message: str = ""
    details: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Ensure types and defaults."""
        if not self.id:
            self.id = str(uuid.uuid4())
        if isinstance(self.event_type, str):
            self.event_type = EventType(self.event_type)
        if self.timestamp is None:
            self.timestamp = datetime.now(timezone.utc)

    def to_dict(self) -> Dict[str, Any]:
        """Convert event to serialized dictionary."""
        return {
            "id": self.id,
            "event_type": self.event_type.value,
            "timestamp": self.timestamp.isoformat(),
            "job_id": self.job_id,
            "resource_id": self.resource_id,
            "message": self.message,
            "details": self.details,
        }
