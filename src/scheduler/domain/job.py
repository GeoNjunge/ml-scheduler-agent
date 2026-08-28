"""Job domain model for ML workloads."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, Optional
import uuid

from .enums import JobPriority, JobStatus, WorkloadType
from .exceptions import ValidationError


@dataclass
class Job:
    """Represents an ML workload job with resource requirements, priority, and lifecycle state."""

    id: str
    name: str
    workload_type: WorkloadType
    status: JobStatus = JobStatus.PENDING
    priority: JobPriority = JobPriority.MEDIUM
    cpu_required: float = 1.0
    memory_required_gb: float = 4.0
    gpu_required: float = 0.0
    estimated_runtime_minutes: float = 60.0
    deadline: Optional[datetime] = None
    submitted_at: Optional[datetime] = None
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    failure_reason: Optional[str] = None

    # Internal runtime execution tracking
    allocated_resource_id: Optional[str] = None
    elapsed_runtime_minutes: float = 0.0

    def __post_init__(self) -> None:
        """Validate fields and normalize types after initialization."""
        if not self.id:
            self.id = str(uuid.uuid4())

        if not self.name or not self.name.strip():
            raise ValidationError("Job name cannot be empty.")

        # Type coercions
        if isinstance(self.workload_type, str):
            self.workload_type = WorkloadType.from_value(self.workload_type)

        if isinstance(self.status, str):
            self.status = JobStatus(self.status)

        if not isinstance(self.priority, JobPriority):
            self.priority = JobPriority.from_value(self.priority)

        self.cpu_required = float(self.cpu_required)
        self.memory_required_gb = float(self.memory_required_gb)
        self.gpu_required = float(self.gpu_required)
        self.estimated_runtime_minutes = float(self.estimated_runtime_minutes)
        self.elapsed_runtime_minutes = float(self.elapsed_runtime_minutes)

        if self.cpu_required < 0:
            raise ValidationError(f"cpu_required must be non-negative, got {self.cpu_required}")
        if self.memory_required_gb < 0:
            raise ValidationError(f"memory_required_gb must be non-negative, got {self.memory_required_gb}")
        if self.gpu_required < 0:
            raise ValidationError(f"gpu_required must be non-negative, got {self.gpu_required}")
        if self.estimated_runtime_minutes <= 0:
            raise ValidationError(
                f"estimated_runtime_minutes must be positive, got {self.estimated_runtime_minutes}"
            )
        if self.elapsed_runtime_minutes < 0:
            raise ValidationError(
                f"elapsed_runtime_minutes must be non-negative, got {self.elapsed_runtime_minutes}"
            )

    @property
    def remaining_runtime_minutes(self) -> float:
        """Return estimated remaining runtime in minutes."""
        return max(0.0, round(self.estimated_runtime_minutes - self.elapsed_runtime_minutes, 4))

    @property
    def progress_pct(self) -> float:
        """Return completion progress as a percentage between 0 and 100."""
        if self.estimated_runtime_minutes <= 0:
            return 100.0 if self.status == JobStatus.COMPLETED else 0.0
        pct = (self.elapsed_runtime_minutes / self.estimated_runtime_minutes) * 100.0
        return min(100.0, max(0.0, round(pct, 2)))

    @property
    def is_terminal(self) -> bool:
        """Check if job has finished in a terminal state."""
        return self.status.is_terminal

    def is_deadline_missed(self, current_time: datetime) -> bool:
        """Check if deadline has already passed."""
        if self.deadline is None:
            return False
        return current_time > self.deadline

    def is_deadline_approaching(
        self, current_time: datetime, threshold_minutes: float = 30.0
    ) -> bool:
        """Check if remaining time until deadline is within threshold or cannot finish in time."""
        if self.deadline is None or self.is_terminal:
            return False
        time_to_deadline_minutes = (self.deadline - current_time).total_seconds() / 60.0
        if time_to_deadline_minutes <= 0:
            return True
        # Approaching if time to deadline is within threshold OR if remaining runtime > time to deadline
        return (
            time_to_deadline_minutes <= threshold_minutes
            or self.remaining_runtime_minutes > time_to_deadline_minutes
        )

    def to_dict(self) -> Dict[str, Any]:
        """Convert job to serialized dictionary."""
        return {
            "id": self.id,
            "name": self.name,
            "workload_type": self.workload_type.value,
            "status": self.status.value,
            "priority": self.priority.name,
            "priority_value": self.priority.value,
            "cpu_required": self.cpu_required,
            "memory_required_gb": self.memory_required_gb,
            "gpu_required": self.gpu_required,
            "estimated_runtime_minutes": self.estimated_runtime_minutes,
            "elapsed_runtime_minutes": self.elapsed_runtime_minutes,
            "remaining_runtime_minutes": self.remaining_runtime_minutes,
            "progress_pct": self.progress_pct,
            "deadline": self.deadline.isoformat() if self.deadline else None,
            "submitted_at": self.submitted_at.isoformat() if self.submitted_at else None,
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "failure_reason": self.failure_reason,
            "allocated_resource_id": self.allocated_resource_id,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Job":
        """Construct Job domain instance from dictionary."""
        deadline = datetime.fromisoformat(data["deadline"]) if data.get("deadline") else None
        submitted_at = datetime.fromisoformat(data["submitted_at"]) if data.get("submitted_at") else None
        started_at = datetime.fromisoformat(data["started_at"]) if data.get("started_at") else None
        completed_at = datetime.fromisoformat(data["completed_at"]) if data.get("completed_at") else None

        return cls(
            id=data["id"],
            name=data["name"],
            workload_type=WorkloadType.from_value(data["workload_type"]),
            status=JobStatus(data.get("status", "PENDING")),
            priority=JobPriority.from_value(data.get("priority", "MEDIUM")),
            cpu_required=float(data.get("cpu_required", 1.0)),
            memory_required_gb=float(data.get("memory_required_gb", 4.0)),
            gpu_required=float(data.get("gpu_required", 0.0)),
            estimated_runtime_minutes=float(data.get("estimated_runtime_minutes", 60.0)),
            deadline=deadline,
            submitted_at=submitted_at,
            started_at=started_at,
            completed_at=completed_at,
            failure_reason=data.get("failure_reason"),
            allocated_resource_id=data.get("allocated_resource_id"),
            elapsed_runtime_minutes=float(data.get("elapsed_runtime_minutes", 0.0)),
        )
