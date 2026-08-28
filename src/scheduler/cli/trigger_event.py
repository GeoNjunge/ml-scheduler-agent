"""CLI trigger utility to construct and publish asynchronous scheduling events locally or to Pub/Sub."""

import argparse
import json
import sys
import uuid
from rich.console import Console
from rich.panel import Panel

from ..agent import AgentConfig, AutonomousAgentRunner
from ..control_plane import DeterministicScheduler
from ..demo.demo_data import create_demo_cluster
from ..events.event_processor import EventProcessor
from ..events.models import AsyncEvent, AsyncEventType
from ..events.pubsub_adapter import LocalInMemoryPubSub


def main():
    parser = argparse.ArgumentParser(
        description="Publish asynchronous ML workload scheduling events locally or to Pub/Sub."
    )
    parser.add_argument(
        "--event",
        "-e",
        required=True,
        choices=[e.value for e in AsyncEventType],
        help="Asynchronous event type to publish (e.g., JOB_SUBMITTED, JOB_FAILED).",
    )
    parser.add_argument(
        "--job-id",
        "-j",
        default=None,
        help="Target workload Job ID.",
    )
    parser.add_argument(
        "--resource-id",
        "-r",
        default=None,
        help="Target compute resource ID.",
    )
    parser.add_argument(
        "--priority",
        "-p",
        default="HIGH",
        choices=["LOW", "MEDIUM", "HIGH", "CRITICAL"],
        help="Job priority level.",
    )
    parser.add_argument(
        "--correlation-id",
        "-c",
        default=None,
        help="Optional custom correlation ID for end-to-end tracing.",
    )
    parser.add_argument(
        "--topic",
        "-t",
        default="ml-workload-events",
        help="Target Pub/Sub topic name (defaults to 'ml-workload-events').",
    )
    parser.add_argument(
        "--no-exec",
        action="store_true",
        help="Only construct and display the event without invoking the agent runner.",
    )

    args = parser.parse_args()
    console = Console()

    # 1. Build Payload and AsyncEvent
    correlation_id = args.correlation_id or str(uuid.uuid4())
    payload = {}
    if args.job_id:
        payload["job_id"] = args.job_id
    if args.resource_id:
        payload["resource_id"] = args.resource_id
    if args.priority:
        payload["priority"] = args.priority

    event = AsyncEvent(
        event_type=AsyncEventType(args.event),
        correlation_id=correlation_id,
        payload=payload,
    )

    console.print(Panel(
        f"[bold yellow]Event ID:[/bold yellow] {event.event_id}\n"
        f"[bold yellow]Event Type:[/bold yellow] {event.event_type.value}\n"
        f"[bold yellow]Correlation ID:[/bold yellow] {event.correlation_id}\n"
        f"[bold yellow]Timestamp:[/bold yellow] {event.timestamp}\n"
        f"[bold yellow]Payload:[/bold yellow] {json.dumps(event.payload, indent=2)}",
        title="📤 Publishing Asynchronous Event",
        border_style="cyan",
    ))

    if args.no_exec:
        console.print("[green]Event successfully formatted (execution skipped with --no-exec).[/green]")
        return

    # 2. Wire Pub/Sub, Agent Runner, and Event Processor
    pubsub = LocalInMemoryPubSub()
    sim = create_demo_cluster()
    scheduler = DeterministicScheduler(backend=sim)
    runner = AutonomousAgentRunner(scheduler=scheduler, config=AgentConfig.from_env())
    processor = EventProcessor(agent_runner=runner)

    # Register subscription callback
    def on_event_received(evt: AsyncEvent):
        console.print(f"📥 [bold green]Pub/Sub Dispatcher received event:[/bold green] {evt.event_type.value} ({evt.event_id})")
        res = processor.process_event(evt)
        console.print(Panel(
            f"[bold yellow]Action Taken:[/bold yellow] {res.selected_action}\n"
            f"[bold yellow]Reasoning:[/bold yellow] {res.reasoning_summary}\n"
            f"[bold yellow]Success:[/bold yellow] [{'bold green' if res.success else 'bold red'}]{res.success}[/]",
            title="🤖 Event Processor Result",
            border_style="green",
        ))

    pubsub.subscribe(subscription="sub-ml-scheduler", callback=on_event_received, topic=args.topic)

    # 3. Publish to topic
    pubsub.publish(topic=args.topic, event=event)
    console.print(f"[bold green]✔ Event successfully published and processed on topic '{args.topic}'![/bold green]\n")


if __name__ == "__main__":
    main()
