"""Pub/Sub event transport adapters: Local in-memory and Google Cloud Pub/Sub."""

from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
import logging
from typing import Any, Callable, Dict, List, Optional, Set
import uuid

from .models import AsyncEvent

logger = logging.getLogger(__name__)


class PubSubAdapter(ABC):
    """Abstract base class for asynchronous Pub/Sub event transport adapters."""

    @abstractmethod
    def publish(self, topic: str, event: AsyncEvent) -> str:
        """Publish an event to a topic. Returns the message identifier."""
        pass

    @abstractmethod
    def subscribe(
        self,
        subscription: str,
        callback: Callable[[AsyncEvent], None],
        topic: Optional[str] = None,
    ) -> Any:
        """Subscribe a callback to a subscription / topic.

        Returns a subscription handle or subscriber future.
        """
        pass

    @abstractmethod
    def close(self) -> None:
        """Shut down and release any connection resources."""
        pass


class LocalInMemoryPubSub(PubSubAdapter):
    """Deterministic, high-performance in-memory Pub/Sub adapter for testing and offline execution."""

    def __init__(self, async_dispatch: bool = False) -> None:
        self.async_dispatch = async_dispatch
        self._topics: Dict[str, List[AsyncEvent]] = {}
        self._subscriptions: Dict[str, str] = {}  # subscription_id -> topic_name
        self._callbacks: Dict[str, List[Callable[[AsyncEvent], None]]] = {}  # topic_name -> [callbacks]
        self._executor = ThreadPoolExecutor(max_workers=4) if async_dispatch else None
        self._closed = False

    def create_topic(self, topic: str) -> None:
        """Explicitly register a topic."""
        if topic not in self._topics:
            self._topics[topic] = []
            self._callbacks[topic] = []

    def create_subscription(self, subscription: str, topic: str) -> None:
        """Bind a subscription name to a topic."""
        self.create_topic(topic)
        self._subscriptions[subscription] = topic

    def publish(self, topic: str, event: AsyncEvent) -> str:
        """Publish an event to a topic and dispatch immediately to all registered subscribers."""
        if self._closed:
            raise RuntimeError("Cannot publish to closed LocalInMemoryPubSub adapter.")

        self.create_topic(topic)
        self._topics[topic].append(event)
        message_id = str(uuid.uuid4())

        callbacks = list(self._callbacks.get(topic, []))
        for cb in callbacks:
            if self.async_dispatch and self._executor:
                self._executor.submit(self._safe_dispatch, cb, event)
            else:
                self._safe_dispatch(cb, event)

        return message_id

    def subscribe(
        self,
        subscription: str,
        callback: Callable[[AsyncEvent], None],
        topic: Optional[str] = None,
    ) -> str:
        """Subscribe a callback function to a subscription name (and optional topic)."""
        if self._closed:
            raise RuntimeError("Cannot subscribe to closed LocalInMemoryPubSub adapter.")

        assigned_topic = topic or self._subscriptions.get(subscription) or subscription
        self.create_subscription(subscription, assigned_topic)

        if assigned_topic not in self._callbacks:
            self._callbacks[assigned_topic] = []
        self._callbacks[assigned_topic].append(callback)

        return subscription

    def _safe_dispatch(self, callback: Callable[[AsyncEvent], None], event: AsyncEvent) -> None:
        """Execute a subscriber callback safely, catching exceptions."""
        try:
            callback(event)
        except Exception as e:
            logger.error(f"Error in subscriber callback for event {event.event_id}: {str(e)}", exc_info=True)

    def get_published_events(self, topic: Optional[str] = None) -> List[AsyncEvent]:
        """Inspect all published events for a topic or across the entire adapter."""
        if topic:
            return list(self._topics.get(topic, []))
        all_events: List[AsyncEvent] = []
        for evts in self._topics.values():
            all_events.extend(evts)
        return all_events

    def clear(self) -> None:
        """Reset all topic event logs and subscriptions."""
        self._topics.clear()
        self._subscriptions.clear()
        self._callbacks.clear()

    def close(self) -> None:
        """Shut down background dispatch executor."""
        self._closed = True
        if self._executor:
            self._executor.shutdown(wait=False)


class CloudPubSubAdapter(PubSubAdapter):
    """Google Cloud Pub/Sub transport adapter for live cloud deployments."""

    def __init__(self, project_id: str) -> None:
        self.project_id = project_id
        try:
            from google.cloud import pubsub_v1
            self.publisher = pubsub_v1.PublisherClient()
            self.subscriber = pubsub_v1.SubscriberClient()
        except Exception as e:
            logger.warning(
                f"Google Cloud Pub/Sub client initialization failed ({str(e)}). "
                "CloudPubSubAdapter will raise on operations."
            )
            self.publisher = None
            self.subscriber = None
        self._streaming_pull_futures: List[Any] = []

    def publish(self, topic: str, event: AsyncEvent) -> str:
        """Publish an event to a Google Cloud Pub/Sub topic."""
        if not self.publisher:
            raise RuntimeError("CloudPubSubAdapter publisher client is not available.")

        topic_path = (
            topic
            if topic.startswith("projects/")
            else self.publisher.topic_path(self.project_id, topic)
        )
        data = event.to_bytes()
        future = self.publisher.publish(
            topic_path,
            data=data,
            event_type=event.event_type.value,
            correlation_id=event.correlation_id,
        )
        return future.result()

    def subscribe(
        self,
        subscription: str,
        callback: Callable[[AsyncEvent], None],
        topic: Optional[str] = None,
    ) -> Any:
        """Subscribe to a Google Cloud Pub/Sub subscription."""
        if not self.subscriber:
            raise RuntimeError("CloudPubSubAdapter subscriber client is not available.")

        subscription_path = (
            subscription
            if subscription.startswith("projects/")
            else self.subscriber.subscription_path(self.project_id, subscription)
        )

        def _message_handler(message: Any) -> None:
            try:
                event = AsyncEvent.from_bytes(message.data)
                callback(event)
                message.ack()
            except Exception as e:
                logger.error(f"Error processing cloud pubsub message: {str(e)}", exc_info=True)
                message.nack()

        streaming_pull_future = self.subscriber.subscribe(
            subscription_path,
            callback=_message_handler,
        )
        self._streaming_pull_futures.append(streaming_pull_future)
        return streaming_pull_future

    def close(self) -> None:
        """Cancel and close all streaming pull futures."""
        for future in self._streaming_pull_futures:
            try:
                future.cancel()
            except Exception:
                pass
        self._streaming_pull_futures.clear()
