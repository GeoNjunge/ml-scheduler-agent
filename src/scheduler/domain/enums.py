"""Domain enumerations for ML workload scheduling."""

from enum import Enum, IntEnum


class JobStatus(str, Enum):
    """Lifecycle status of a job."""
    PENDING = "PENDING"
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    PAUSED = "PAUSED"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"

    @property
    def is_terminal(self) -> bool:
        """Return whether this status represents a finished job."""
        return self in (JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED)

    @property
    def is_active(self) -> bool:
        """Return whether this job is actively scheduled or running."""
        return self in (JobStatus.QUEUED, JobStatus.RUNNING, JobStatus.PAUSED)


class JobPriority(IntEnum):
    """Job scheduling priority levels (higher integer = higher priority)."""
    LOW = 10
    MEDIUM = 20
    HIGH = 30
    CRITICAL = 40

    @classmethod
    def from_value(cls, val: "JobPriority | int | str") -> "JobPriority":
        """Convert string or int to JobPriority."""
        if isinstance(val, cls):
            return val
        if isinstance(val, int):
            if val == 1:
                return cls.LOW
            if val == 2:
                return cls.MEDIUM
            if val == 3:
                return cls.HIGH
            if val == 4:
                return cls.CRITICAL
            return cls(val)
        if isinstance(val, str):
            val_upper = val.strip().upper()
            if val_upper in cls.__members__:
                return cls[val_upper]
            try:
                int_val = int(val_upper)
                if int_val == 1:
                    return cls.LOW
                if int_val == 2:
                    return cls.MEDIUM
                if int_val == 3:
                    return cls.HIGH
                if int_val == 4:
                    return cls.CRITICAL
                return cls(int_val)
            except ValueError:
                pass
        raise ValueError(f"Invalid JobPriority: {val}")


class WorkloadType(str, Enum):
    """Types of ML workloads."""
    TRAINING = "TRAINING"
    FINE_TUNING = "FINE_TUNING"
    INFERENCE = "INFERENCE"
    EMBEDDING = "EMBEDDING"
    EVALUATION = "EVALUATION"
    DATA_PREPROCESSING = "DATA_PREPROCESSING"

    @classmethod
    def from_value(cls, val: "WorkloadType | str") -> "WorkloadType":
        """Convert string to WorkloadType."""
        if isinstance(val, cls):
            return val
        if isinstance(val, str):
            val_upper = val.strip().upper()
            if val_upper in cls.__members__:
                return cls[val_upper]
        raise ValueError(f"Invalid WorkloadType: {val}")


class ResourceType(str, Enum):
    """Types of compute resources."""
    GPU_A100_80GB = "GPU_A100_80GB"
    GPU_V100_32GB = "GPU_V100_32GB"
    GPU_T4_16GB = "GPU_T4_16GB"
    GPU_H100_80GB = "GPU_H100_80GB"
    CPU_STANDARD = "CPU_STANDARD"
    CPU_HIGHMEM = "CPU_HIGHMEM"

    @classmethod
    def from_value(cls, val: "ResourceType | str") -> "ResourceType":
        """Convert string to ResourceType."""
        if isinstance(val, cls):
            return val
        if isinstance(val, str):
            val_upper = val.strip().upper()
            if val_upper in cls.__members__:
                return cls[val_upper]
        return cls(val)


class ResourceStatus(str, Enum):
    """Status of a compute resource."""
    IDLE = "IDLE"
    BUSY = "BUSY"
    PAUSED = "PAUSED"
    SPIKED = "SPIKED"
    MAINTENANCE = "MAINTENANCE"
    OFFLINE = "OFFLINE"

    @classmethod
    def from_value(cls, val: "ResourceStatus | str") -> "ResourceStatus":
        """Convert string to ResourceStatus with tolerance for SPIKE/SPIKED variants."""
        if isinstance(val, cls):
            return val
        if isinstance(val, str):
            val_upper = val.strip().upper()
            if val_upper == "SPIKE":
                return cls.SPIKED
            if val_upper in cls.__members__:
                return cls[val_upper]
        return cls(val)

    @property
    def is_available(self) -> bool:
        """Return whether the resource can accept workloads."""
        return self in (ResourceStatus.IDLE, ResourceStatus.BUSY)


class ProviderType(str, Enum):
    """Compute provider types for compute nodes."""
    SIMULATED = "SIMULATED"
    GCP = "GCP"

    @classmethod
    def from_value(cls, val: "ProviderType | str") -> "ProviderType":
        """Convert string to ProviderType with aliases."""
        if isinstance(val, cls):
            return val
        if isinstance(val, str):
            val_upper = val.strip().upper()
            if val_upper in ("REAL_GCP", "GCP", "GCP_VM", "COMPUTE_ENGINE"):
                return cls.GCP
            if val_upper in ("SIMULATED", "SIM", "LOCAL"):
                return cls.SIMULATED
            if val_upper in cls.__members__:
                return cls[val_upper]
        return cls(val)


class ExecutionMode(str, Enum):
    """Execution mode toggle for cluster/node workloads."""
    SIMULATED = "SIMULATED"
    REAL_GCP = "REAL_GCP"

    @classmethod
    def from_value(cls, val: "ExecutionMode | str") -> "ExecutionMode":
        """Convert string to ExecutionMode with aliases."""
        if isinstance(val, cls):
            return val
        if isinstance(val, str):
            val_upper = val.strip().upper()
            if val_upper in ("GCP", "REAL_GCP", "GCP_VM", "COMPUTE_ENGINE"):
                return cls.REAL_GCP
            if val_upper in ("SIMULATED", "SIM", "LOCAL"):
                return cls.SIMULATED
            if val_upper in cls.__members__:
                return cls[val_upper]
        return cls(val)


class EventType(str, Enum):
    """Types of cluster and job events."""
    JOB_SUBMITTED = "JOB_SUBMITTED"
    JOB_STARTED = "JOB_STARTED"
    JOB_PAUSED = "JOB_PAUSED"
    JOB_RESUMED = "JOB_RESUMED"
    JOB_COMPLETED = "JOB_COMPLETED"
    JOB_FAILED = "JOB_FAILED"
    JOB_CANCELLED = "JOB_CANCELLED"
    JOB_PRIORITY_CHANGED = "JOB_PRIORITY_CHANGED"
    RESOURCE_SPIKE = "RESOURCE_SPIKE"
    RESOURCE_FREED = "RESOURCE_FREED"
    DEADLINE_APPROACHING = "DEADLINE_APPROACHING"

