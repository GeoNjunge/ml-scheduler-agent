from __future__ import annotations

"""Idempotent Event Processor coordinating asynchronous Pub/Sub message handling and audit persistence."""

from datetime import datetime, timezone
import logging
import time
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set, Union

from ..agent.decision import DecisionRecord
from .models import AsyncEvent, AsyncEventType

if TYPE_CHECKING:
    from ..agent.runner import AutonomousAgentRunner
    from ..storage.interfaces import StorageRepository

logger = logging.getLogger(__name__)


class EventProcessor:
    """Idempotent processor that receives, validates, and dispatches asynchronous cluster events

    to the Autonomous Agent Runner, ensuring deduplication, audit persistence, and transient failure retries.
    """

    def __init__(
        self,
        agent_runner: AutonomousAgentRunner,
        storage_repository: Optional[StorageRepository] = None,
        max_retries: int = 3,
        retry_backoff_sec: float = 0.01,
    ) -> None:
        self.agent_runner = agent_runner
        self.storage_repository = storage_repository
        self.max_retries = max_retries
        self.retry_backoff_sec = retry_backoff_sec
        # In-memory fast idempotency caches
        self._processed_events: Dict[str, DecisionRecord] = {}
        self._failed_events: List[Dict[str, Any]] = []
        self._execution_count: int = 0

    @property
    def processed_event_ids(self) -> Set[str]:
        """Set of processed event identifiers."""
        return set(self._processed_events.keys())

    @property
    def execution_count(self) -> int:
        """Total number of actual agent executions (excluding idempotent skips)."""
        return self._execution_count

    @property
    def failed_events(self) -> List[Dict[str, Any]]:
        """List of records for unparseable or rejected events."""
        return list(self._failed_events)

    def process_raw_message(self, raw_message: Union[bytes, str, Dict[str, Any], AsyncEvent]) -> Optional[DecisionRecord]:
        """Parse raw incoming wire data (bytes/JSON/dict) and dispatch to process_event safely.

        Malformed messages are logged and recorded without raising unhandled exceptions.
        """
        try:
            if isinstance(raw_message, AsyncEvent):
                event = raw_message
            elif isinstance(raw_message, bytes):
                event = AsyncEvent.from_bytes(raw_message)
            elif isinstance(raw_message, str):
                event = AsyncEvent.from_json(raw_message)
            elif isinstance(raw_message, dict):
                event = AsyncEvent.from_dict(raw_message)
            else:
                raise ValueError(f"Unsupported message type: {type(raw_message).__name__}")
        except Exception as e:
            err_msg = f"Malformed event rejected: {str(e)}"
            logger.warning(err_msg)
            self._failed_events.append({
                "raw_message": str(raw_message),
                "error": str(e),
                "timestamp": datetime.now(timezone.utc).isoformat(),
            })
            return None

        return self.process_event(event)

    def process_event(self, event: AsyncEvent) -> DecisionRecord:
        """Process an AsyncEvent idempotently with retries and persistent audit logging."""
        # 1. Persist incoming event to storage repository for audit trail
        if self.storage_repository and hasattr(self.storage_repository, "events"):
            try:
                self.storage_repository.events.save_event(event)
            except Exception as e:
                logger.warning(f"Could not persist event {event.event_id} to repository: {str(e)}")

        # 2. Idempotency Check: prevent duplicate execution for identical event_id or correlation_id
        if event.event_id in self._processed_events:
            logger.info(f"Event '{event.event_id}' already processed. Returning cached DecisionRecord.")
            return self._processed_events[event.event_id]

        if event.correlation_id in self._processed_events:
            logger.info(f"Correlation ID '{event.correlation_id}' already processed. Returning cached DecisionRecord.")
            return self._processed_events[event.correlation_id]

        # Check persistent decision storage for existing correlation_id if configured
        if self.storage_repository and hasattr(self.storage_repository, "decisions") and event.correlation_id:
            try:
                persisted_decs = self.storage_repository.decisions.list_decisions(correlation_id=event.correlation_id)
                if persisted_decs:
                    cached_rec = persisted_decs[0]
                    self._processed_events[event.event_id] = cached_rec
                    self._processed_events[event.correlation_id] = cached_rec
                    return cached_rec
            except Exception as e:
                logger.debug(f"Persistent decision lookup skipped: {str(e)}")

        # 3. Transient Failure Retry Loop
        last_error: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            try:
                self._execution_count += 1
                decision_record = self.agent_runner.handle_event(
                    triggering_event=event.event_type.value,
                    context_details=event.payload,
                    correlation_id=event.correlation_id,
                )

                # Store in memory idempotency cache
                self._processed_events[event.event_id] = decision_record
                self._processed_events[event.correlation_id] = decision_record

                # Persist decision record to storage repository
                if self.storage_repository and hasattr(self.storage_repository, "decisions"):
                    try:
                        self.storage_repository.decisions.save_decision(decision_record)
                    except Exception as e:
                        logger.warning(f"Could not persist decision record to repository: {str(e)}")

                return decision_record

            except Exception as exc:
                last_error = exc
                logger.warning(
                    f"Attempt {attempt}/{self.max_retries} failed for event '{event.event_id}': {str(exc)}"
                )
                if attempt < self.max_retries:
                    time.sleep(self.retry_backoff_sec * attempt)

        # 4. All retries exhausted -> Return structured failure DecisionRecord
        failed_record = DecisionRecord(
            triggering_event=event.event_type.value,
            correlation_id=event.correlation_id,
            observed_state={},
            selected_action="event_processing_failed",
            affected_job_id=event.payload.get("job_id"),
            affected_resource_id=event.payload.get("resource_id"),
            reasoning_summary=f"Event processing failed after {self.max_retries} attempts. Error: {str(last_error)}",
            expected_outcome="Successfully execute autonomous agent reasoning.",
            actual_outcome=f"Transient errors exhausted: {str(last_error)}",
            success=False,
            actions_taken=[],
            timestamp=datetime.now(timezone.utc),
        )
        self._processed_events[event.event_id] = failed_record
        self._processed_events[event.correlation_id] = failed_record

        if self.storage_repository and hasattr(self.storage_repository, "decisions"):
            try:
                self.storage_repository.decisions.save_decision(failed_record)
            except Exception:
                pass

        return failed_record

    def clear_cache(self) -> None:
        """Clear idempotency and error caches."""
        self._processed_events.clear()
        self._failed_events.clear()
        self._execution_count = 0
