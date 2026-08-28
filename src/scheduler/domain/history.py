"""Workload history domain model tracking previous job executions."""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

from .enums import JobPriority, JobStatus, WorkloadType
from .job import Job


@dataclass
class JobExecutionRecord:
    """Historical execution record of an ML workload."""

    job_id: str
    job_name: str
    workload_type: WorkloadType
    priority: JobPriority
    status: JobStatus
    completed_at: datetime
    actual_runtime_minutes: float
    estimated_runtime_minutes: float
    cpu_used: float
    memory_used_gb: float
    gpu_used: float
    resource_id: Optional[str] = None
    submitted_at: Optional[datetime] = None
    started_at: Optional[datetime] = None
    failure_reason: Optional[str] = None

    def __post_init__(self) -> None:
        """Validate and normalize fields."""
        if isinstance(self.workload_type, str):
            self.workload_type = WorkloadType.from_value(self.workload_type)
        if isinstance(self.priority, (str, int)) and not isinstance(self.priority, JobPriority):
            self.priority = JobPriority.from_value(self.priority)
        if isinstance(self.status, str):
            self.status = JobStatus(self.status)

    @classmethod
    def from_job(
        cls,
        job: Job,
        completed_at: datetime,
        resource_id: Optional[str] = None,
    ) -> "JobExecutionRecord":
        """Create execution record from a completed or failed Job instance."""
        return cls(
            job_id=job.id,
            job_name=job.name,
            workload_type=job.workload_type,
            priority=job.priority,
            status=job.status,
            completed_at=completed_at,
            actual_runtime_minutes=job.elapsed_runtime_minutes,
            estimated_runtime_minutes=job.estimated_runtime_minutes,
            cpu_used=job.cpu_required,
            memory_used_gb=job.memory_required_gb,
            gpu_used=job.gpu_required,
            resource_id=resource_id or job.allocated_resource_id,
            submitted_at=job.submitted_at,
            started_at=job.started_at,
            failure_reason=job.failure_reason,
        )

    def to_dict(self) -> Dict[str, Any]:
        """Convert record to serialized dictionary."""
        return {
            "job_id": self.job_id,
            "job_name": self.job_name,
            "workload_type": self.workload_type.value,
            "priority": self.priority.name,
            "status": self.status.value,
            "resource_id": self.resource_id,
            "submitted_at": self.submitted_at.isoformat() if self.submitted_at else None,
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "completed_at": self.completed_at.isoformat(),
            "actual_runtime_minutes": self.actual_runtime_minutes,
            "estimated_runtime_minutes": self.estimated_runtime_minutes,
            "cpu_used": self.cpu_used,
            "memory_used_gb": self.memory_used_gb,
            "gpu_used": self.gpu_used,
            "failure_reason": self.failure_reason,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "JobExecutionRecord":
        """Construct JobExecutionRecord from dictionary."""
        submitted_at = datetime.fromisoformat(data["submitted_at"]) if data.get("submitted_at") else None
        started_at = datetime.fromisoformat(data["started_at"]) if data.get("started_at") else None
        completed_at = datetime.fromisoformat(data["completed_at"]) if data.get("completed_at") else datetime.now()

        return cls(
            job_id=data["job_id"],
            job_name=data["job_name"],
            workload_type=WorkloadType.from_value(data["workload_type"]),
            priority=JobPriority.from_value(data["priority"]),
            status=JobStatus(data["status"]),
            completed_at=completed_at,
            actual_runtime_minutes=float(data["actual_runtime_minutes"]),
            estimated_runtime_minutes=float(data["estimated_runtime_minutes"]),
            cpu_used=float(data["cpu_used"]),
            memory_used_gb=float(data["memory_used_gb"]),
            gpu_used=float(data["gpu_used"]),
            resource_id=data.get("resource_id"),
            submitted_at=submitted_at,
            started_at=started_at,
            failure_reason=data.get("failure_reason"),
        )


@dataclass
class WorkloadHistory:
    """Historical archive of past job executions and aggregate statistics."""

    records: List[JobExecutionRecord] = field(default_factory=list)

    def add_record(self, record: JobExecutionRecord) -> None:
        """Add an execution record to the history."""
        self.records.append(record)

    def get_records(
        self,
        job_id: Optional[str] = None,
        workload_type: Optional[WorkloadType] = None,
        status: Optional[JobStatus] = None,
    ) -> List[JobExecutionRecord]:
        """Query execution records matching filter criteria."""
        results = self.records
        if job_id is not None:
            results = [r for r in results if r.job_id == job_id]
        if workload_type is not None:
            results = [r for r in results if r.workload_type == workload_type]
        if status is not None:
            results = [r for r in results if r.status == status]
        return results

    def get_completed_records(self) -> List[JobExecutionRecord]:
        """Get all successful execution records."""
        return [r for r in self.records if r.status == JobStatus.COMPLETED]

    def get_failed_records(self) -> List[JobExecutionRecord]:
        """Get all failed execution records."""
        return [r for r in self.records if r.status == JobStatus.FAILED]

    def get_average_runtime(self, workload_type: Optional[WorkloadType] = None) -> float:
        """Calculate average runtime for completed jobs, optionally filtered by workload type."""
        completed = self.get_completed_records()
        if workload_type is not None:
            completed = [r for r in completed if r.workload_type == workload_type]
        if not completed:
            return 0.0
        total_time = sum(r.actual_runtime_minutes for r in completed)
        return round(total_time / len(completed), 2)

    def get_success_rate(self) -> float:
        """Calculate overall success rate as percentage (0.0 to 100.0)."""
        if not self.records:
            return 100.0
        success_count = sum(1 for r in self.records if r.status == JobStatus.COMPLETED)
        return round((success_count / len(self.records)) * 100.0, 2)

    def to_dict(self) -> Dict[str, Any]:
        """Convert history to serialized dictionary."""
        return {
            "total_records": len(self.records),
            "success_rate_pct": self.get_success_rate(),
            "average_runtime_minutes": self.get_average_runtime(),
            "records": [r.to_dict() for r in self.records],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "WorkloadHistory":
        """Construct WorkloadHistory from serialized dictionary."""
        records = [JobExecutionRecord.from_dict(r) for r in data.get("records", [])]
        return cls(records=records)
