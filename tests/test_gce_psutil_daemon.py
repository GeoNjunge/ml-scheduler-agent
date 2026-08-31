"""Tests for Google Compute Engine psutil Telemetry Daemon.

Verifies:
1. Live host OS telemetry sampling (RAM, CPU%, VRAM calculations) via psutil.
2. Direct Firestore synchronization for node status and compute metrics.
3. Multiprocessing worker spawning on assigned active_job_id.
4. Preemption and kill signal reconciliation terminating workers and freeing system memory.
5. 3 GCE node topologies (A100, T4, High-Mem CPU) and priority eviction invariants.
"""

from datetime import datetime, timezone
import time
from unittest.mock import MagicMock, patch
import pytest

from scheduler.compute_engine.psutil_daemon import (
    ComputeNodeDaemon,
    consume_resources,
    get_gce_node_id,
)
from scheduler.domain.enums import JobPriority, JobStatus, ResourceType, WorkloadType
from scheduler.domain.job import Job
from scheduler.domain.resource import ComputeResource
from scheduler.storage.in_memory_adapter import InMemoryStorageRepository


class MockFirestoreDoc:
    def __init__(self, data=None, exists=True):
        self._data = data or {}
        self.exists = exists

    def to_dict(self):
        return dict(self._data)


class MockFirestoreCollection:
    def __init__(self):
        self._docs = {}

    def document(self, doc_id):
        return MockFirestoreDocRef(self, str(doc_id))


class MockFirestoreDocRef:
    def __init__(self, collection, doc_id):
        self.collection = collection
        self.doc_id = doc_id

    def set(self, data, merge=False):
        if merge and self.doc_id in self.collection._docs:
            self.collection._docs[self.doc_id].update(data)
        else:
            self.collection._docs[self.doc_id] = dict(data)

    def get(self):
        if self.doc_id in self.collection._docs:
            return MockFirestoreDoc(self.collection._docs[self.doc_id], exists=True)
        return MockFirestoreDoc({}, exists=False)


class MockFirestoreClient:
    def __init__(self):
        self.collections = {
            "resources": MockFirestoreCollection(),
            "jobs": MockFirestoreCollection(),
            "decisions": MockFirestoreCollection(),
        }

    def collection(self, name):
        if name not in self.collections:
            self.collections[name] = MockFirestoreCollection()
        return self.collections[name]


def test_daemon_telemetry_payload_generation():
    """Verify daemon collects live psutil metrics and calculates A100/T4 VRAM correctly."""
    db = MockFirestoreClient()

    # 1. A100 node
    daemon_a100 = ComputeNodeDaemon(node_id="node-gpu-a100-1", firestore_client=db)
    telem_a100 = daemon_a100.get_telemetry_payload()
    assert telem_a100["node_id"] == "node-gpu-a100-1"
    assert telem_a100["vram_capacity_gb"] == 80.0
    assert telem_a100["ram_capacity_gb"] > 0
    assert "cpu_util_pct" in telem_a100
    assert telem_a100["status"] in ("IDLE", "BUSY", "SPIKE")

    # 2. T4 node
    daemon_t4 = ComputeNodeDaemon(node_id="node-gpu-t4-1", firestore_client=db)
    telem_t4 = daemon_t4.get_telemetry_payload()
    assert telem_t4["node_id"] == "node-gpu-t4-1"
    assert telem_t4["vram_capacity_gb"] == 16.0

    # 3. High-mem CPU node
    daemon_cpu = ComputeNodeDaemon(node_id="node-cpu-highmem-1", firestore_client=db)
    telem_cpu = daemon_cpu.get_telemetry_payload()
    assert telem_cpu["node_id"] == "node-cpu-highmem-1"
    assert telem_cpu["vram_capacity_gb"] == 256.0


def test_daemon_firestore_heartbeat_sync():
    """Verify daemon writes live heartbeat document to Firestore /resources collection."""
    db = MockFirestoreClient()
    daemon = ComputeNodeDaemon(node_id="node-gpu-a100-1", firestore_client=db)

    daemon.update_firestore_telemetry()

    doc = db.collection("resources").document("node-gpu-a100-1").get().to_dict()
    assert doc["node_id"] == "node-gpu-a100-1"
    assert doc["vram_capacity_gb"] == 80.0
    assert "last_heartbeat" in doc
    assert "allocated_cpu" in doc


def test_daemon_worker_spawn_and_preemption_reconciliation():
    """Verify daemon spawns process when job is assigned and terminates worker upon preemption."""
    db = MockFirestoreClient()
    daemon = ComputeNodeDaemon(node_id="node-gpu-a100-1", firestore_client=db)

    # 1. Seed job in /jobs
    db.collection("jobs").document("job-batch-embed-001").set({
        "id": "job-batch-embed-001",
        "name": "Batch Document Embedding",
        "required_ram_gb": 0.05,  # 50MB for fast unit test
        "priority": "LOW",
        "status": "RUNNING",
    })

    # 2. Assign job to node in /resources
    db.collection("resources").document("node-gpu-a100-1").set({
        "active_job_id": "job-batch-embed-001",
    })

    # 3. Step daemon -> should spawn worker process
    daemon.step()
    assert "job-batch-embed-001" in daemon.active_workers
    proc = daemon.active_workers["job-batch-embed-001"]
    assert proc.is_alive()

    # 4. Simulate preemption: mutate /resources to new CRITICAL job
    db.collection("jobs").document("job-llm-finetune-003").set({
        "id": "job-llm-finetune-003",
        "name": "Customer Support LoRA",
        "required_ram_gb": 0.05,
        "priority": "CRITICAL",
        "status": "RUNNING",
    })
    db.collection("resources").document("node-gpu-a100-1").set({
        "active_job_id": "job-llm-finetune-003",
    })

    # 5. Step daemon -> old worker must be killed, new worker spawned
    daemon.step()
    assert "job-batch-embed-001" not in daemon.active_workers
    assert "job-llm-finetune-003" in daemon.active_workers
    new_proc = daemon.active_workers["job-llm-finetune-003"]
    assert new_proc.is_alive()

    # Clean up
    daemon.stop()
    assert len(daemon.active_workers) == 0


def test_daemon_stop_cleans_all_workers():
    """Verify daemon.stop() terminates and reclaims all multiprocessing workers."""
    db = MockFirestoreClient()
    daemon = ComputeNodeDaemon(node_id="node-cpu-highmem-1", firestore_client=db)

    db.collection("jobs").document("job-feature-prep-004").set({
        "id": "job-feature-prep-004",
        "name": "Feature Engineering",
        "required_ram_gb": 0.01,
        "priority": "MEDIUM",
        "status": "RUNNING",
    })
    db.collection("resources").document("node-cpu-highmem-1").set({
        "active_job_id": "job-feature-prep-004",
    })

    daemon.step()
    assert "job-feature-prep-004" in daemon.active_workers

    daemon.stop()
    assert len(daemon.active_workers) == 0
