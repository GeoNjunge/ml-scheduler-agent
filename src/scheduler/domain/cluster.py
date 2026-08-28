"""ClusterState domain model representing cluster snapshot."""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List

from .enums import JobStatus
from .job import Job
from .resource import ComputeResource


@dataclass
class ClusterState:
    """Represents a point-in-time snapshot of the cluster, its resources, jobs, and overall utilization."""

    resources: Dict[str, ComputeResource]
    jobs: Dict[str, Job]
    queue: List[str]
    current_time: datetime

    @property
    def total_cpu_capacity(self) -> float:
        """Total CPU capacity across all resources."""
        return sum(r.cpu_capacity for r in self.resources.values())

    @property
    def total_memory_capacity_gb(self) -> float:
        """Total memory capacity in GB across all resources."""
        return sum(r.memory_capacity_gb for r in self.resources.values())

    @property
    def total_gpu_capacity(self) -> float:
        """Total GPU capacity across all resources."""
        return sum(r.gpu_capacity for r in self.resources.values())

    @property
    def total_cpu_allocated(self) -> float:
        """Total CPU units currently allocated."""
        return sum(r.allocated_cpu for r in self.resources.values())

    @property
    def total_memory_allocated_gb(self) -> float:
        """Total memory in GB currently allocated."""
        return sum(r.allocated_memory_gb for r in self.resources.values())

    @property
    def total_gpu_allocated(self) -> float:
        """Total GPU units currently allocated."""
        return sum(r.allocated_gpu for r in self.resources.values())

    @property
    def overall_cpu_utilization_pct(self) -> float:
        """Overall cluster CPU utilization percentage."""
        if self.total_cpu_capacity <= 0:
            return 0.0
        return round((self.total_cpu_allocated / self.total_cpu_capacity) * 100.0, 2)

    @property
    def overall_memory_utilization_pct(self) -> float:
        """Overall cluster Memory utilization percentage."""
        if self.total_memory_capacity_gb <= 0:
            return 0.0
        return round((self.total_memory_allocated_gb / self.total_memory_capacity_gb) * 100.0, 2)

    @property
    def overall_gpu_utilization_pct(self) -> float:
        """Overall cluster GPU utilization percentage."""
        if self.total_gpu_capacity <= 0:
            return 0.0
        return round((self.total_gpu_allocated / self.total_gpu_capacity) * 100.0, 2)

    @property
    def running_jobs(self) -> List[Job]:
        """List of currently running jobs."""
        return [j for j in self.jobs.values() if j.status == JobStatus.RUNNING]

    @property
    def queued_jobs(self) -> List[Job]:
        """List of jobs currently waiting in the queue."""
        return [self.jobs[jid] for jid in self.queue if jid in self.jobs]

    @property
    def paused_jobs(self) -> List[Job]:
        """List of currently paused jobs."""
        return [j for j in self.jobs.values() if j.status == JobStatus.PAUSED]

    @property
    def completed_jobs(self) -> List[Job]:
        """List of successfully completed jobs."""
        return [j for j in self.jobs.values() if j.status == JobStatus.COMPLETED]

    @property
    def failed_jobs(self) -> List[Job]:
        """List of failed jobs."""
        return [j for j in self.jobs.values() if j.status == JobStatus.FAILED]

    def to_dict(self) -> Dict[str, Any]:
        """Convert snapshot to serialized dictionary."""
        return {
            "current_time": self.current_time.isoformat(),
            "overall_utilization": {
                "cpu_utilization_pct": self.overall_cpu_utilization_pct,
                "memory_utilization_pct": self.overall_memory_utilization_pct,
                "gpu_utilization_pct": self.overall_gpu_utilization_pct,
                "total_cpu_capacity": self.total_cpu_capacity,
                "total_cpu_allocated": self.total_cpu_allocated,
                "total_memory_capacity_gb": self.total_memory_capacity_gb,
                "total_memory_allocated_gb": self.total_memory_allocated_gb,
                "total_gpu_capacity": self.total_gpu_capacity,
                "total_gpu_allocated": self.total_gpu_allocated,
            },
            "counts": {
                "total_resources": len(self.resources),
                "total_jobs": len(self.jobs),
                "running": len(self.running_jobs),
                "queued": len(self.queued_jobs),
                "paused": len(self.paused_jobs),
                "completed": len(self.completed_jobs),
                "failed": len(self.failed_jobs),
            },
            "resources": {rid: r.to_dict() for rid, r in self.resources.items()},
            "jobs": {jid: j.to_dict() for jid, j in self.jobs.items()},
            "queue": list(self.queue),
        }

    def summary(self) -> str:
        """Return human-readable summary of the cluster state."""
        return (
            f"ClusterState @ {self.current_time.strftime('%Y-%m-%d %H:%M:%S UTC')} | "
            f"Nodes: {len(self.resources)} | "
            f"Jobs: {len(self.running_jobs)} running, {len(self.queued_jobs)} queued, {len(self.paused_jobs)} paused | "
            f"CPU: {self.overall_cpu_utilization_pct}% ({self.total_cpu_allocated}/{self.total_cpu_capacity}) | "
            f"RAM: {self.overall_memory_utilization_pct}% ({self.total_memory_allocated_gb}/{self.total_memory_capacity_gb}GB) | "
            f"GPU: {self.overall_gpu_utilization_pct}% ({self.total_gpu_allocated}/{self.total_gpu_capacity})"
        )

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ClusterState":
        """Construct ClusterState snapshot from serialized dictionary."""
        resources = {rid: ComputeResource.from_dict(rdata) for rid, rdata in data.get("resources", {}).items()}
        jobs = {jid: Job.from_dict(jdata) for jid, jdata in data.get("jobs", {}).items()}
        curr_time = datetime.fromisoformat(data["current_time"]) if "current_time" in data else datetime.now()
        queue = data.get("queue", [])
        return cls(
            resources=resources,
            jobs=jobs,
            queue=queue,
            current_time=curr_time,
        )
