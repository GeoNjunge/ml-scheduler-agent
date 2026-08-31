"""Realistic demo scenario generator for ML Workload Scheduler."""

from datetime import datetime, timedelta, timezone
from typing import Tuple

from ..domain.enums import ExecutionMode, JobPriority, JobStatus, ProviderType, ResourceType, WorkloadType

from ..domain.job import Job
from ..domain.resource import ComputeResource
from ..simulator.simulator import ClusterSimulator


def create_demo_cluster(start_time: datetime | None = None) -> ClusterSimulator:
    """Instantiate a simulator loaded with realistic demo compute nodes and workloads.

    The demo scenario demonstrates:
    - 3 compute resources (GPU A100, GPU T4, High-memory CPU node)
    - 4 workloads across LOW, MEDIUM, HIGH, and CRITICAL priorities
    - A low-priority batch embedding job currently occupying the high-end A100 GPU
    - A critical deadline-sensitive LLM fine-tuning job queued and awaiting GPU resources
    - A high-priority computer vision training job running on the T4 GPU
    - A medium-priority CPU feature-engineering job queued for compute
    """
    initial_time = (
        start_time
        if start_time is not None
        else datetime(2026, 8, 26, 9, 0, 0, tzinfo=timezone.utc)
    )
    sim = ClusterSimulator(start_time=initial_time)

    # 1. Register Compute Resources
    gpu_a100 = ComputeResource(
        id="node-gpu-a100-1",
        resource_type=ResourceType.GPU_A100_80GB,
        cpu_capacity=16.0,
        memory_capacity_gb=128.0,
        gpu_capacity=1.0,
    )
    gpu_t4 = ComputeResource(
        id="node-gpu-t4-1",
        resource_type=ResourceType.GPU_T4_16GB,
        cpu_capacity=8.0,
        memory_capacity_gb=32.0,
        gpu_capacity=1.0,
    )
    cpu_highmem = ComputeResource(
        id="node-cpu-highmem-1",
        resource_type=ResourceType.CPU_HIGHMEM,
        cpu_capacity=32.0,
        memory_capacity_gb=256.0,
        gpu_capacity=0.0,
    )

    sim.add_resource(gpu_a100)
    sim.add_resource(gpu_t4)
    sim.add_resource(cpu_highmem)

    # 2. Low-priority workload occupying A100 GPU (Preemption target)
    low_priority_job = sim.create_job(
        id="job-batch-embed-001",
        name="Batch Document Embedding",
        workload_type=WorkloadType.EMBEDDING,
        priority=JobPriority.LOW,
        cpu_required=4.0,
        memory_required_gb=2.5,
        gpu_required=1.0,
        estimated_runtime_minutes=120.0,
    )
    sim.submit_job(low_priority_job)
    sim.start_job(low_priority_job.id, gpu_a100.id)
    low_priority_job.elapsed_runtime_minutes = 15.0

    # 3. High-priority computer vision training job occupying T4 GPU
    high_priority_job = sim.create_job(
        id="job-vision-train-002",
        name="ResNet50 Training",
        workload_type=WorkloadType.TRAINING,
        priority=JobPriority.HIGH,
        cpu_required=8.0,
        memory_required_gb=12.0,
        gpu_required=1.0,
        estimated_runtime_minutes=60.0,
        deadline=initial_time + timedelta(minutes=180),
    )
    sim.submit_job(high_priority_job)
    sim.start_job(high_priority_job.id, gpu_t4.id)
    high_priority_job.elapsed_runtime_minutes = 10.0

    # 4. Critical deadline-sensitive LLM fine-tuning job waiting in queue (Requires eviction)
    deadline_sensitive_job = sim.create_job(
        id="job-llm-finetune-003",
        name="Customer Support LoRA",
        workload_type=WorkloadType.FINE_TUNING,
        priority=JobPriority.CRITICAL,
        cpu_required=8.0,
        memory_required_gb=64.0,
        gpu_required=1.0,
        estimated_runtime_minutes=45.0,
        deadline=initial_time + timedelta(minutes=60),  # 60 min deadline for 45 min job!
    )
    sim.submit_job(deadline_sensitive_job)

    # 5. Medium-priority CPU feature-engineering job waiting in queue (Fits idle capacity)
    cpu_prep_job = sim.create_job(
        id="job-feature-prep-004",
        name="Feature Engineering",
        workload_type=WorkloadType.DATA_PREPROCESSING,
        priority=JobPriority.MEDIUM,
        cpu_required=16.0,
        memory_required_gb=1.0,
        gpu_required=0.0,
        estimated_runtime_minutes=30.0,
        deadline=initial_time + timedelta(minutes=240),
    )
    sim.submit_job(cpu_prep_job)

    return sim


def create_demo_compute_registry(start_time: datetime | None = None) -> "ComputeRegistry":
    """Instantiate a dynamic ComputeRegistry loaded with demo compute node specifications."""
    from ..compute_engine.registry import ComputeNodeSpec, ComputeRegistry

    initial_time = (
        start_time
        if start_time is not None
        else datetime(2026, 8, 26, 9, 0, 0, tzinfo=timezone.utc)
    )
    registry = ComputeRegistry(start_time=initial_time, global_execution_mode=ExecutionMode.REAL_GCP)

    # Register dynamic GCP compute nodes
    registry.register_node(
        ComputeNodeSpec(
            node_id="node-gpu-a100-1",
            gpu_type="GPU_A100_80GB",
            vram_gb=80.0,
            cpu_cores=16.0,
            memory_gb=128.0,
            provider_type="GCP",
            execution_mode="REAL_GCP",
        )
    )
    registry.register_node(
        ComputeNodeSpec(
            node_id="node-gpu-t4-1",
            gpu_type="GPU_T4_16GB",
            vram_gb=16.0,
            cpu_cores=8.0,
            memory_gb=32.0,
            provider_type="GCP",
            execution_mode="REAL_GCP",
        )
    )
    registry.register_node(
        ComputeNodeSpec(
            node_id="node-cpu-highmem-1",
            gpu_type="CPU_HIGHMEM",
            vram_gb=0.0,
            cpu_cores=32.0,
            memory_gb=256.0,
            provider_type="GCP",
            execution_mode="REAL_GCP",
        )
    )


    # Register workloads
    low_priority_job = registry.create_job(
        id="job-batch-embed-001",
        name="Batch Document Embedding",
        workload_type=WorkloadType.EMBEDDING,
        priority=JobPriority.LOW,
        cpu_required=4.0,
        memory_required_gb=2.5,
        gpu_required=1.0,
        estimated_runtime_minutes=120.0,
    )
    registry.submit_job(low_priority_job)
    registry.start_job(low_priority_job.id, "node-gpu-a100-1")
    low_priority_job.elapsed_runtime_minutes = 15.0

    high_priority_job = registry.create_job(
        id="job-vision-train-002",
        name="ResNet50 Training",
        workload_type=WorkloadType.TRAINING,
        priority=JobPriority.HIGH,
        cpu_required=8.0,
        memory_required_gb=12.0,
        gpu_required=1.0,
        estimated_runtime_minutes=60.0,
        deadline=initial_time + timedelta(minutes=180),
    )
    registry.submit_job(high_priority_job)
    registry.start_job(high_priority_job.id, "node-gpu-t4-1")
    high_priority_job.elapsed_runtime_minutes = 10.0

    deadline_sensitive_job = registry.create_job(
        id="job-llm-finetune-003",
        name="Customer Support LoRA",
        workload_type=WorkloadType.FINE_TUNING,
        priority=JobPriority.CRITICAL,
        cpu_required=8.0,
        memory_required_gb=64.0,
        gpu_required=1.0,
        estimated_runtime_minutes=45.0,
        deadline=initial_time + timedelta(minutes=60),
    )
    registry.submit_job(deadline_sensitive_job)

    cpu_prep_job = registry.create_job(
        id="job-feature-prep-004",
        name="Feature Engineering",
        workload_type=WorkloadType.DATA_PREPROCESSING,
        priority=JobPriority.MEDIUM,
        cpu_required=16.0,
        memory_required_gb=1.0,
        gpu_required=0.0,
        estimated_runtime_minutes=30.0,
        deadline=initial_time + timedelta(minutes=240),
    )
    registry.submit_job(cpu_prep_job)

    return registry

