"""Unit tests for ComputeResource domain model."""

import pytest

from scheduler.domain.enums import ResourceStatus, ResourceType
from scheduler.domain.exceptions import ResourceCapacityError, ResourceUnavailableError, ValidationError
from scheduler.domain.resource import ComputeResource


def test_resource_initialization_and_properties():
    res = ComputeResource(
        id="gpu-node-1",
        resource_type=ResourceType.GPU_A100_80GB,
        cpu_capacity=16.0,
        memory_capacity_gb=128.0,
        gpu_capacity=1.0,
    )
    assert res.id == "gpu-node-1"
    assert res.resource_type == ResourceType.GPU_A100_80GB
    assert res.status == ResourceStatus.IDLE
    assert res.available_cpu == 16.0
    assert res.available_memory_gb == 128.0
    assert res.available_gpu == 1.0
    assert not res.is_occupied
    assert res.can_accommodate(cpu_req=8.0, mem_req_gb=64.0, gpu_req=1.0)


def test_resource_validations():
    with pytest.raises(ValidationError, match="cpu_capacity must be positive"):
        ComputeResource(
            id="bad-cpu",
            resource_type=ResourceType.CPU_STANDARD,
            cpu_capacity=0,
            memory_capacity_gb=16.0,
        )

    with pytest.raises(ValidationError, match="memory_capacity_gb must be positive"):
        ComputeResource(
            id="bad-mem",
            resource_type=ResourceType.CPU_STANDARD,
            cpu_capacity=4.0,
            memory_capacity_gb=-8.0,
        )


def test_resource_allocation_and_release():
    res = ComputeResource(
        id="gpu-node-2",
        resource_type=ResourceType.GPU_V100_32GB,
        cpu_capacity=8.0,
        memory_capacity_gb=32.0,
        gpu_capacity=1.0,
    )

    res.allocate_job(
        job_id="job-100",
        cpu_req=4.0,
        mem_req_gb=16.0,
        gpu_req=1.0,
    )
    assert res.status == ResourceStatus.BUSY
    assert res.current_job_id == "job-100"
    assert res.allocated_cpu == 4.0
    assert res.allocated_memory_gb == 16.0
    assert res.allocated_gpu == 1.0
    assert res.available_cpu == 4.0
    assert res.available_memory_gb == 16.0
    assert res.available_gpu == 0.0
    assert res.cpu_utilization == 50.0
    assert res.memory_utilization == 50.0
    assert res.gpu_utilization == 100.0
    assert res.is_occupied

    # Cannot allocate second job while occupied
    assert not res.can_accommodate(cpu_req=2.0, mem_req_gb=4.0, gpu_req=0.0)
    with pytest.raises(ResourceUnavailableError, match="Already occupied"):
        res.allocate_job("job-101", 2.0, 4.0, 0.0)

    # Release job
    res.release_job()
    assert res.status == ResourceStatus.IDLE
    assert res.current_job_id is None
    assert res.allocated_cpu == 0.0
    assert res.available_cpu == 8.0
    assert res.cpu_utilization == 0.0
    assert not res.is_occupied


def test_resource_capacity_exceeded():
    res = ComputeResource(
        id="gpu-node-3",
        resource_type=ResourceType.GPU_T4_16GB,
        cpu_capacity=8.0,
        memory_capacity_gb=16.0,
        gpu_capacity=1.0,
    )

    with pytest.raises(ResourceCapacityError, match="Insufficient CPU"):
        res.allocate_job("job-cpu-hungry", cpu_req=16.0, mem_req_gb=8.0, gpu_req=0.0)

    with pytest.raises(ResourceCapacityError, match="Insufficient Memory"):
        res.allocate_job("job-ram-hungry", cpu_req=4.0, mem_req_gb=32.0, gpu_req=0.0)

    with pytest.raises(ResourceCapacityError, match="Insufficient GPU"):
        res.allocate_job("job-gpu-hungry", cpu_req=4.0, mem_req_gb=8.0, gpu_req=2.0)


def test_resource_offline_maintenance_behavior():
    res = ComputeResource(
        id="offline-node",
        resource_type=ResourceType.CPU_STANDARD,
        cpu_capacity=16.0,
        memory_capacity_gb=32.0,
        status=ResourceStatus.OFFLINE,
    )
    assert not res.can_accommodate(cpu_req=2.0, mem_req_gb=4.0, gpu_req=0.0)
    with pytest.raises(ResourceUnavailableError, match="OFFLINE"):
        res.allocate_job("job-offline", cpu_req=2.0, mem_req_gb=4.0, gpu_req=0.0)
