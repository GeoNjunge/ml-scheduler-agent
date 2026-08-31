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
    def priority_value(self) -> int:
        """Return integer weight of job priority (e.g. 10, 20, 30, 40)."""
        return self.priority.value if hasattr(self.priority, "value") else int(self.priority)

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

    @property
    def assigned_node(self) -> Optional[str]:
        """Alias for allocated_resource_id for Firestore schema compatibility."""
        return self.allocated_resource_id

    @assigned_node.setter
    def assigned_node(self, val: Optional[str]) -> None:
        self.allocated_resource_id = val

    @property
    def required_resource_type(self) -> str:
        """Alias for workload_type string for Firestore schema compatibility."""
        return self.workload_type.value if hasattr(self.workload_type, "value") else str(self.workload_type)

    @property
    def task_type(self) -> str:
        """Alias for workload_type string for GCE telemetry daemon and UI compatibility."""
        return self.workload_type.value if hasattr(self.workload_type, "value") else str(self.workload_type)

    @property
    def required_ram_gb(self) -> float:
        """Alias for memory_required_gb for GCE telemetry daemon and Firestore schema compatibility."""
        return self.memory_required_gb

    @required_ram_gb.setter
    def required_ram_gb(self, val: float) -> None:
        self.memory_required_gb = float(val)

    def to_dict(self) -> Dict[str, Any]:
        """Convert job to serialized dictionary with SSOT field aliases."""
        w_type_val = self.workload_type.value if hasattr(self.workload_type, "value") else str(self.workload_type)
        status_val = self.status.value if hasattr(self.status, "value") else str(self.status)
        prio_name = self.priority.name if hasattr(self.priority, "name") else str(self.priority)
        prio_val = self.priority.value if hasattr(self.priority, "value") else int(self.priority)

        return {
            "id": self.id,
            "job_id": self.id,
            "name": self.name,
            "task_name": self.name,
            "workload_type": w_type_val,
            "required_resource_type": w_type_val,
            "task_type": w_type_val,
            "status": status_val,
            "priority": prio_name,
            "priority_value": prio_val,
            "cpu_required": self.cpu_required,
            "memory_required_gb": self.memory_required_gb,
            "required_ram_gb": self.memory_required_gb,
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
            "assigned_node": self.allocated_resource_id,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Job":
        """Construct Job domain instance from dictionary with flexible aliases."""
        deadline = None
        if data.get("deadline"):
            deadline = data["deadline"] if isinstance(data["deadline"], datetime) else datetime.fromisoformat(data["deadline"])
        submitted_at = None
        if data.get("submitted_at"):
            submitted_at = data["submitted_at"] if isinstance(data["submitted_at"], datetime) else datetime.fromisoformat(data["submitted_at"])
        started_at = None
        if data.get("started_at"):
            started_at = data["started_at"] if isinstance(data["started_at"], datetime) else datetime.fromisoformat(data["started_at"])
        completed_at = None
        if data.get("completed_at"):
            completed_at = data["completed_at"] if isinstance(data["completed_at"], datetime) else datetime.fromisoformat(data["completed_at"])

        w_type = data.get("workload_type") or data.get("required_resource_type") or data.get("task_type") or WorkloadType.TRAINING
        allocated_res = data.get("allocated_resource_id") if data.get("allocated_resource_id") is not None else data.get("assigned_node")
        prio_val = data.get("priority", "MEDIUM")

        mem_req = (
            data.get("memory_required_gb")
            if data.get("memory_required_gb") is not None
            else data.get("required_ram_gb", 4.0)
        )

        job_id = str(data.get("id") or data.get("job_id"))
        job_name = str(data.get("name") or data.get("task_name") or job_id)

        est_runtime = float(data.get("estimated_runtime_minutes", 60.0))
        elapsed_runtime = float(data.get("elapsed_runtime_minutes", 0.0))
        if "progress_pct" in data and "elapsed_runtime_minutes" not in data:
            pct = float(data["progress_pct"])
            elapsed_runtime = (pct / 100.0) * est_runtime

        return cls(
            id=job_id,
            name=job_name,
            workload_type=WorkloadType.from_value(w_type),
            status=JobStatus(data.get("status", "PENDING")),
            priority=JobPriority.from_value(prio_val),
            cpu_required=float(data.get("cpu_required", 1.0)),
            memory_required_gb=float(mem_req),
            gpu_required=float(data.get("gpu_required", 0.0)),
            estimated_runtime_minutes=est_runtime,
            deadline=deadline,
            submitted_at=submitted_at,
            started_at=started_at,
            completed_at=completed_at,
            failure_reason=data.get("failure_reason"),
            allocated_resource_id=allocated_res,
            elapsed_runtime_minutes=elapsed_runtime,
        )
