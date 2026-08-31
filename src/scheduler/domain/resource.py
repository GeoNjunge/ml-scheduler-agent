"""ComputeResource domain model for ML compute nodes."""

from dataclasses import dataclass
from typing import Any, Dict, Optional
import uuid

from .enums import ExecutionMode, ProviderType, ResourceStatus, ResourceType
from .exceptions import ResourceCapacityError, ResourceUnavailableError, ValidationError


@dataclass
class ComputeResource:
    """Represents a compute resource/node (e.g., GPU instance, CPU worker) in the cluster."""

    id: str
    resource_type: ResourceType
    cpu_capacity: float
    memory_capacity_gb: float
    gpu_capacity: float = 0.0
    cpu_utilization: float = 0.0
    memory_utilization: float = 0.0
    gpu_utilization: float = 0.0
    status: ResourceStatus = ResourceStatus.IDLE
    current_job_id: Optional[str] = None

    # Internal tracking of allocated quantities
    allocated_cpu: float = 0.0
    allocated_memory_gb: float = 0.0
    allocated_gpu: float = 0.0

    # Dynamic Compute Management fields
    provider_type: ProviderType = ProviderType.GCP
    execution_mode: ExecutionMode = ExecutionMode.REAL_GCP
    vram_gb: float = 0.0
    cpu_cores: float = 0.0


    def __post_init__(self) -> None:
        """Validate and normalize fields."""
        if not self.id:
            self.id = str(uuid.uuid4())

        if isinstance(self.resource_type, str):
            self.resource_type = ResourceType.from_value(self.resource_type)

        if isinstance(self.status, str):
            self.status = ResourceStatus.from_value(self.status)

        if isinstance(self.provider_type, str):
            self.provider_type = ProviderType.from_value(self.provider_type)

        if isinstance(self.execution_mode, str):
            self.execution_mode = ExecutionMode.from_value(self.execution_mode)

        self.cpu_capacity = float(self.cpu_capacity)
        self.memory_capacity_gb = float(self.memory_capacity_gb)
        self.gpu_capacity = float(self.gpu_capacity)
        self.cpu_utilization = float(self.cpu_utilization)
        self.memory_utilization = float(self.memory_utilization)
        self.gpu_utilization = float(self.gpu_utilization)
        self.allocated_cpu = float(self.allocated_cpu)
        self.allocated_memory_gb = float(self.allocated_memory_gb)
        self.allocated_gpu = float(self.allocated_gpu)

        if self.cpu_cores <= 0.0:
            self.cpu_cores = self.cpu_capacity
        else:
            self.cpu_cores = float(self.cpu_cores)

        if self.vram_gb <= 0.0 and self.gpu_capacity > 0:
            if self.resource_type == ResourceType.GPU_A100_80GB:
                self.vram_gb = 80.0
            elif self.resource_type == ResourceType.GPU_T4_16GB:
                self.vram_gb = 16.0
            else:
                self.vram_gb = self.memory_capacity_gb
        else:
            self.vram_gb = float(self.vram_gb)



        if self.cpu_capacity <= 0:
            raise ValidationError(f"cpu_capacity must be positive, got {self.cpu_capacity}")
        if self.memory_capacity_gb <= 0:
            raise ValidationError(f"memory_capacity_gb must be positive, got {self.memory_capacity_gb}")
        if self.gpu_capacity < 0:
            raise ValidationError(f"gpu_capacity must be non-negative, got {self.gpu_capacity}")

    @property
    def available_cpu(self) -> float:
        """Return available unallocated CPU units."""
        return max(0.0, round(self.cpu_capacity - self.allocated_cpu, 4))

    @property
    def available_memory_gb(self) -> float:
        """Return available unallocated memory in GB."""
        return max(0.0, round(self.memory_capacity_gb - self.allocated_memory_gb, 4))

    @property
    def available_gpu(self) -> float:
        """Return available unallocated GPU units."""
        return max(0.0, round(self.gpu_capacity - self.allocated_gpu, 4))

    @property
    def is_occupied(self) -> bool:
        """Return True if currently executing a job."""
        return self.current_job_id is not None

    @property
    def is_available(self) -> bool:
        """Return True if resource is idle, unallocated, and online."""
        return not self.is_occupied and self.status not in (ResourceStatus.OFFLINE, ResourceStatus.MAINTENANCE)

    def can_accommodate(self, cpu_req: float, mem_req_gb: float, gpu_req: float) -> bool:
        """Check if resource has sufficient free capacity and is in an available state."""
        if self.status in (ResourceStatus.OFFLINE, ResourceStatus.MAINTENANCE):
            return False
        if self.is_occupied:
            return False
        return (
            cpu_req <= self.available_cpu
            and mem_req_gb <= self.available_memory_gb
            and gpu_req <= self.available_gpu
        )

    def allocate_job(
        self,
        job_id: str,
        cpu_req: float,
        mem_req_gb: float,
        gpu_req: float,
    ) -> None:
        """Allocate resource capacity to a job and update utilization metrics."""
        if self.status in (ResourceStatus.OFFLINE, ResourceStatus.MAINTENANCE):
            raise ResourceUnavailableError(
                f"Cannot allocate job {job_id} to resource {self.id}: Resource status is {self.status.value}"
            )
        if self.is_occupied:
            raise ResourceUnavailableError(
                f"Cannot allocate job {job_id} to resource {self.id}: Already occupied by job {self.current_job_id}"
            )

        # Validate capacity
        if cpu_req > self.available_cpu:
            raise ResourceCapacityError(
                f"Insufficient CPU on {self.id}: required {cpu_req}, available {self.available_cpu}"
            )
        if mem_req_gb > self.available_memory_gb:
            raise ResourceCapacityError(
                f"Insufficient Memory on {self.id}: required {mem_req_gb}GB, available {self.available_memory_gb}GB"
            )
        if gpu_req > self.available_gpu:
            raise ResourceCapacityError(
                f"Insufficient GPU on {self.id}: required {gpu_req}, available {self.available_gpu}"
            )

        self.current_job_id = job_id
        self.allocated_cpu = cpu_req
        self.allocated_memory_gb = mem_req_gb
        self.allocated_gpu = gpu_req

        # Calculate utilization percentage (0-100)
        self.cpu_utilization = round((self.allocated_cpu / self.cpu_capacity) * 100.0, 2)
        self.memory_utilization = round((self.allocated_memory_gb / self.memory_capacity_gb) * 100.0, 2)
        self.gpu_utilization = (
            round((self.allocated_gpu / self.gpu_capacity) * 100.0, 2)
            if self.gpu_capacity > 0
            else 0.0
        )
        self.status = ResourceStatus.BUSY

    def release_job(self) -> None:
        """Release currently running job and reset allocations/utilization."""
        self.current_job_id = None
        self.allocated_cpu = 0.0
        self.allocated_memory_gb = 0.0
        self.allocated_gpu = 0.0
        self.cpu_utilization = 0.0
        self.memory_utilization = 0.0
        self.gpu_utilization = 0.0
        if self.status != ResourceStatus.OFFLINE and self.status != ResourceStatus.MAINTENANCE:
            self.status = ResourceStatus.IDLE

    def update_utilization(
        self,
        cpu_utilization: Optional[float] = None,
        memory_utilization: Optional[float] = None,
        gpu_utilization: Optional[float] = None,
        status: Optional[ResourceStatus] = None,
    ) -> None:
        """Update telemetry utilization values."""
        if cpu_utilization is not None:
            self.cpu_utilization = max(0.0, min(100.0, float(cpu_utilization)))
        if memory_utilization is not None:
            self.memory_utilization = max(0.0, min(100.0, float(memory_utilization)))
        if gpu_utilization is not None:
            self.gpu_utilization = max(0.0, min(100.0, float(gpu_utilization)))
        if status is not None:
            self.status = status

    @property
    def node_id(self) -> str:
        """Alias for id for GCE telemetry daemon and Firestore schema compatibility."""
        return self.id

    @property
    def ram_used_gb(self) -> float:
        """Alias for allocated_memory_gb for GCE telemetry daemon and Firestore schema compatibility."""
        return self.allocated_memory_gb

    @property
    def ram_capacity_gb(self) -> float:
        """Alias for memory_capacity_gb for GCE telemetry daemon and Firestore schema compatibility."""
        return self.memory_capacity_gb

    @property
    def cpu_util_pct(self) -> float:
        """Alias for cpu_utilization for GCE telemetry daemon and Firestore schema compatibility."""
        return self.cpu_utilization

    @property
    def capacity_cpu(self) -> float:
        """Alias for cpu_capacity for Firestore schema compatibility."""
        return self.cpu_capacity

    @property
    def capacity_gpu(self) -> float:
        """Alias for gpu_capacity for Firestore schema compatibility."""
        return self.gpu_capacity

    @property
    def vram_capacity_gb(self) -> float:
        """Alias for memory_capacity_gb for Firestore schema compatibility."""
        return self.memory_capacity_gb

    @property
    def vram_allocated_gb(self) -> float:
        """Alias for allocated_memory_gb for Firestore schema compatibility."""
        return self.allocated_memory_gb

    @property
    def active_job_id(self) -> Optional[str]:
        """Alias for current_job_id for Firestore schema compatibility."""
        return self.current_job_id

    @active_job_id.setter
    def active_job_id(self, val: Optional[str]) -> None:
        self.current_job_id = val

    @property
    def gpu_type(self) -> str:
        """Alias for resource_type string for Firestore schema compatibility."""
        return self.resource_type.value if hasattr(self.resource_type, "value") else str(self.resource_type)

    def to_dict(self) -> Dict[str, Any]:
        """Convert compute resource to serialized dictionary with SSOT field aliases."""
        r_type_val = self.resource_type.value if hasattr(self.resource_type, "value") else str(self.resource_type)
        status_val = self.status.value if hasattr(self.status, "value") else str(self.status)
        prov_val = self.provider_type.value if hasattr(self.provider_type, "value") else str(self.provider_type)
        exec_val = self.execution_mode.value if hasattr(self.execution_mode, "value") else str(self.execution_mode)
        return {
            "id": self.id,
            "node_id": self.id,
            "resource_type": r_type_val,
            "gpu_type": r_type_val,
            "cpu_capacity": self.cpu_capacity,
            "capacity_cpu": self.cpu_capacity,
            "cpu_cores": self.cpu_cores,
            "memory_capacity_gb": self.memory_capacity_gb,
            "vram_capacity_gb": self.memory_capacity_gb,
            "ram_capacity_gb": self.memory_capacity_gb,
            "vram_gb": self.vram_gb,
            "gpu_capacity": self.gpu_capacity,
            "capacity_gpu": self.gpu_capacity,
            "cpu_utilization": self.cpu_utilization,
            "cpu_util_pct": self.cpu_utilization,
            "memory_utilization": self.memory_utilization,
            "gpu_utilization": self.gpu_utilization,
            "allocated_cpu": self.allocated_cpu,
            "allocated_memory_gb": self.allocated_memory_gb,
            "vram_allocated_gb": self.allocated_memory_gb,
            "ram_used_gb": self.allocated_memory_gb,
            "allocated_gpu": self.allocated_gpu,
            "available_cpu": self.available_cpu,
            "available_memory_gb": self.available_memory_gb,
            "available_gpu": self.available_gpu,
            "status": status_val,
            "provider_type": prov_val,
            "execution_mode": exec_val,
            "current_job_id": self.current_job_id,
            "active_job_id": self.current_job_id,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ComputeResource":
        """Construct ComputeResource domain instance from dictionary with flexible aliases."""
        res_type = data.get("resource_type") or data.get("gpu_type")
        cpu_cap = (
            data.get("cpu_capacity")
            if data.get("cpu_capacity") is not None
            else data.get("capacity_cpu")
            if data.get("capacity_cpu") is not None
            else data.get("cpu_cores", 1.0)
        )
        mem_cap = (
            data.get("memory_capacity_gb")
            if data.get("memory_capacity_gb") is not None
            else data.get("vram_capacity_gb")
            if data.get("vram_capacity_gb") is not None
            else data.get("vram_gb")
            if data.get("vram_gb") is not None
            else data.get("ram_capacity_gb", 4.0)
        )
        gpu_cap = data.get("gpu_capacity") if data.get("gpu_capacity") is not None else data.get("capacity_gpu", 0.0)
        alloc_cpu = data.get("allocated_cpu", 0.0)
        alloc_mem = (
            data.get("allocated_memory_gb")
            if data.get("allocated_memory_gb") is not None
            else data.get("vram_allocated_gb")
            if data.get("vram_allocated_gb") is not None
            else data.get("ram_used_gb", 0.0)
        )
        alloc_gpu = data.get("allocated_gpu") if data.get("allocated_gpu") is not None else data.get("vram_allocated_gpu", 0.0)
        cur_job = data.get("current_job_id") if data.get("current_job_id") is not None else data.get("active_job_id")
        status_val = data.get("status", "IDLE")

        cpu_util = (
            data.get("cpu_utilization")
            if data.get("cpu_utilization") is not None
            else data.get("cpu_util_pct", 0.0)
        )

        res_id = str(data.get("id") or data.get("node_id"))
        prov_type = data.get("provider_type", "SIMULATED")
        exec_mode = data.get("execution_mode", "SIMULATED")
        vram_gb = data.get("vram_gb", 0.0)
        cpu_cores = data.get("cpu_cores", float(cpu_cap))

        return cls(
            id=res_id,
            resource_type=ResourceType.from_value(res_type) if res_type else ResourceType.CPU_STANDARD,
            cpu_capacity=float(cpu_cap),
            memory_capacity_gb=float(mem_cap),
            gpu_capacity=float(gpu_cap),
            cpu_utilization=float(cpu_util),
            memory_utilization=float(data.get("memory_utilization", 0.0)),
            gpu_utilization=float(data.get("gpu_utilization", 0.0)),
            status=ResourceStatus.from_value(status_val) if status_val is not None else ResourceStatus.IDLE,
            current_job_id=cur_job,
            allocated_cpu=float(alloc_cpu),
            allocated_memory_gb=float(alloc_mem),
            allocated_gpu=float(alloc_gpu),
            provider_type=ProviderType.from_value(prov_type),
            execution_mode=ExecutionMode.from_value(exec_mode),
            vram_gb=float(vram_gb),
            cpu_cores=float(cpu_cores),
        )
