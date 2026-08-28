#!/usr/bin/env python3
"""Interactive demo script showing Phase 3 Autonomous ML Workload Scheduler Agent in action."""

import json
import sys
from pathlib import Path

# Add src directory to PYTHONPATH
sys.path.insert(0, str(Path(__file__).parent / "src"))

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table

from scheduler.agent import AgentConfig, AutonomousAgentRunner, DecisionRecord
from scheduler.control_plane import DeterministicScheduler
from scheduler.demo.demo_data import create_demo_cluster
from scheduler.domain.enums import JobPriority, JobStatus, ResourceStatus


def print_header(console: Console, title: str):
    console.print()
    console.print(Panel(f"[bold cyan]{title}[/bold cyan]", box=box.ROUNDED))


def display_cluster_state(console: Console, scheduler: DeterministicScheduler):
    state = scheduler.inspect_cluster()

    # Resources Table
    res_table = Table(title="🖥️  Compute Resources", box=box.SIMPLE_HEAVY)
    res_table.add_column("Node ID", style="bold white")
    res_table.add_column("Type", style="cyan")
    res_table.add_column("Status", style="magenta")
    res_table.add_column("Current Job", style="green")
    res_table.add_column("CPU Util", justify="right")
    res_table.add_column("RAM Util", justify="right")
    res_table.add_column("GPU Util", justify="right")

    for res in state.resources.values():
        status_color = (
            "green"
            if res.status == ResourceStatus.IDLE
            else ("yellow" if res.status == ResourceStatus.BUSY else "red")
        )
        res_table.add_row(
            res.id,
            res.resource_type.value,
            f"[{status_color}]{res.status.value}[/{status_color}]",
            res.current_job_id or "[dim]None[/dim]",
            f"{res.cpu_utilization:.1f}% ({res.allocated_cpu}/{res.cpu_capacity})",
            f"{res.memory_utilization:.1f}% ({res.allocated_memory_gb}/{res.memory_capacity_gb}GB)",
            f"{res.gpu_utilization:.1f}% ({res.allocated_gpu}/{res.gpu_capacity})",
        )
    console.print(res_table)

    # Jobs Table
    job_table = Table(title="📦 Workloads", box=box.SIMPLE_HEAVY)
    job_table.add_column("Job ID", style="bold white")
    job_table.add_column("Name", style="blue")
    job_table.add_column("Type", style="cyan")
    job_table.add_column("Priority", style="bold")
    job_table.add_column("Status", style="magenta")
    job_table.add_column("Node", style="green")
    job_table.add_column("Progress", justify="right")
    job_table.add_column("Est / Elapsed", justify="right")

    for job in state.jobs.values():
        prio_color = (
            "red"
            if job.priority == JobPriority.CRITICAL
            else (
                "yellow"
                if job.priority == JobPriority.HIGH
                else ("blue" if job.priority == JobPriority.MEDIUM else "dim")
            )
        )
        status_color = (
            "green"
            if job.status == JobStatus.RUNNING
            else (
                "yellow"
                if job.status == JobStatus.QUEUED
                else ("cyan" if job.status == JobStatus.PAUSED else "white")
            )
        )
        job_table.add_row(
            job.id,
            job.name,
            job.workload_type.value,
            f"[{prio_color}]{job.priority.name}[/{prio_color}]",
            f"[{status_color}]{job.status.value}[/{status_color}]",
            job.allocated_resource_id or "[dim]None[/dim]",
            f"{job.progress_pct:.1f}%",
            f"{job.elapsed_runtime_minutes:.0f}/{job.estimated_runtime_minutes:.0f}m",
        )
    console.print(job_table)
    console.print(f"[bold]Cluster Summary:[/bold] {state.summary()}\n")


def display_decision_record(console: Console, record: DecisionRecord):
    console.print(Panel(
        f"[bold yellow]Triggering Event:[/bold yellow] {record.triggering_event}\n"
        f"[bold yellow]Selected Action:[/bold yellow] {record.selected_action}\n"
        f"[bold yellow]Affected Job:[/bold yellow] {record.affected_job_id}\n"
        f"[bold yellow]Affected Resource:[/bold yellow] {record.affected_resource_id}\n"
        f"[bold yellow]Reasoning Summary:[/bold yellow] {record.reasoning_summary}\n"
        f"[bold yellow]Expected Outcome:[/bold yellow] {record.expected_outcome}\n"
        f"[bold yellow]Actual Outcome:[/bold yellow] {record.actual_outcome}\n"
        f"[bold yellow]Success:[/bold yellow] [{'bold green' if record.success else 'bold red'}]{record.success}[/]\n"
        f"[bold yellow]Tools Invoked:[/bold yellow] {len(record.actions_taken)} calls",
        title="🤖 Autonomous Agent Decision Record (`DecisionRecord`)",
        box=box.ROUNDED,
    ))


def main():
    console = Console()
    print_header(console, "Autonomous ML Workload Scheduler - Phase 3 Google ADK Agent Demo")

    console.print("[dim]1. Initializing simulator, control plane, and autonomous ADK agent...[/dim]")
    sim = create_demo_cluster()
    scheduler = DeterministicScheduler(backend=sim)
    config = AgentConfig.from_env()
    agent_runner = AutonomousAgentRunner(scheduler=scheduler, config=config)

    # Subscribe to event stream
    def event_logger(evt):
        console.print(f"  [bold green]► EVENT [[{evt.event_type.value}]]:[/bold green] {evt.message}")

    sim.subscribe(event_logger)

    print_header(console, "Initial Cluster State (T=0m)")
    display_cluster_state(console, scheduler)

    print_header(console, "Step 1: Event Trigger & Autonomous Agent Invocation")
    console.print("[yellow]Trigger Event:[/yellow] 'CRITICAL_JOB_SUBMITTED' for 'job-llm-finetune-003'")
    console.print("[cyan]Agent runs 7-step behavior protocol through typed ADK tools...[/cyan]\n")

    record = agent_runner.handle_event(
        triggering_event="CRITICAL_JOB_SUBMITTED",
        context_details={"job_id": "job-llm-finetune-003", "priority": "CRITICAL"},
    )

    display_decision_record(console, record)

    print_header(console, "Step 2: Cluster State After Autonomous Preemption")
    display_cluster_state(console, scheduler)

    print_header(console, "Step 3: Advance Simulated Time by 45 Minutes (T=45m)")
    console.print("[cyan]Advancing simulated clock by 45 minutes...[/cyan]")
    scheduler.advance_time(45.0)
    display_cluster_state(console, scheduler)

    print_header(console, "Step 4: Resume Preempted Workload")
    console.print("[cyan]Critical workload completed. Resuming low-priority pipeline...[/cyan]")
    resume_res = scheduler.resume_job("job-batch-embed-001", "node-gpu-a100-1")
    console.print(f"[bold green]✔ Resume Action Result:[/bold green] {resume_res.message}")
    display_cluster_state(console, scheduler)

    print_header(console, "Step 5: Verified Execution History & Decision Logs")
    history = scheduler.inspect_job_history()
    hist_table = Table(title="📜 Workload Execution History", box=box.SIMPLE_HEAVY)
    hist_table.add_column("Job ID", style="bold white")
    hist_table.add_column("Name", style="blue")
    hist_table.add_column("Type", style="cyan")
    hist_table.add_column("Status", style="green")
    hist_table.add_column("Runtime", justify="right")
    hist_table.add_column("Completed At")

    for rec in history:
        hist_table.add_row(
            rec.job_id,
            rec.job_name,
            rec.workload_type.value,
            rec.status.value,
            f"{rec.actual_runtime_minutes:.1f}m",
            rec.completed_at.strftime("%H:%M:%S UTC"),
        )
    console.print(hist_table)

    print_header(console, "✅ Phase 3 Google ADK Agent Implementation Completed Successfully!")


if __name__ == "__main__":
    main()
