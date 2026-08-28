"""Storage and persistent repository interfaces and adapters (InMemory & Firestore)."""

from .firestore_adapter import (
    FirestoreDecisionRepository,
    FirestoreEventRepository,
    FirestoreExecutionRepository,
    FirestoreJobRepository,
    FirestoreResourceRepository,
    FirestoreStorageRepository,
    sanitize_payload,
)
from .in_memory_adapter import (
    InMemoryDecisionRepository,
    InMemoryEventRepository,
    InMemoryExecutionRepository,
    InMemoryJobRepository,
    InMemoryResourceRepository,
    InMemoryStorageRepository,
)
from .interfaces import (
    DecisionRepository,
    EventRepository,
    ExecutionRepository,
    JobRepository,
    ResourceRepository,
    StorageRepository,
)

__all__ = [
    # Interfaces
    "JobRepository",
    "ResourceRepository",
    "EventRepository",
    "DecisionRepository",
    "ExecutionRepository",
    "StorageRepository",
    # In Memory Adapters
    "InMemoryJobRepository",
    "InMemoryResourceRepository",
    "InMemoryEventRepository",
    "InMemoryDecisionRepository",
    "InMemoryExecutionRepository",
    "InMemoryStorageRepository",
    # Firestore Adapters
    "FirestoreJobRepository",
    "FirestoreResourceRepository",
    "FirestoreEventRepository",
    "FirestoreDecisionRepository",
    "FirestoreExecutionRepository",
    "FirestoreStorageRepository",
    "sanitize_payload",
]
