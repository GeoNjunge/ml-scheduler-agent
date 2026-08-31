"""CLI Compute Control Utility for Dynamic ML Compute Management.

Allows terminal operators to:
1. Register new compute node specifications dynamically.
2. List registered compute nodes, providers, and real-time metrics.
3. Toggle execution modes globally or per-node (SIMULATED vs REAL_GCP).
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Dict, List, Optional
import urllib.error
import urllib.request

from ..compute_engine.registry import ComputeNodeSpec, ComputeRegistry
from ..domain.enums import ExecutionMode, ProviderType, ResourceStatus


def _send_request(url: str, method: str = "GET", data: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Helper to send HTTP request to dashboard API."""
    req_data = json.dumps(data).encode("utf-8") if data is not None else None
    headers = {"Content-Type": "application/json"}
    req = urllib.request.Request(url, data=req_data, headers=headers, method=method)
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read().decode("utf-8"))


def cmd_list(args: argparse.Namespace) -> None:
    """List registered compute nodes and real-time telemetry."""
    server_url = args.server_url.rstrip("/")
    try:
        nodes = _send_request(f"{server_url}/api/compute/nodes")
        print(f"\n{'NODE ID':<20} {'TYPE / GPU':<20} {'CPU':<8} {'VRAM':<10} {'RAM':<10} {'PROVIDER':<12} {'MODE':<12} {'STATUS':<10}")
        print("-" * 105)
        for n in nodes:
            node_id = n.get("node_id") or n.get("id", "N/A")
            gpu_type = n.get("gpu_type") or n.get("resource_type", "CPU_STANDARD")
            cpu = str(n.get("cpu_cores") or n.get("cpu_capacity", 0))
            vram = f"{n.get('vram_gb') or n.get('memory_capacity_gb', 0)} GB"
            ram = f"{n.get('memory_capacity_gb', 0)} GB"
            prov = n.get("provider_type", "SIMULATED")
            mode = n.get("execution_mode", "SIMULATED")
            status = n.get("status", "IDLE")
            print(f"{node_id:<20} {gpu_type:<20} {cpu:<8} {vram:<10} {ram:<10} {prov:<12} {mode:<12} {status:<10}")
        print(f"\nTotal Registered Nodes: {len(nodes)}\n")
    except Exception as e:
        print(f"Error querying dashboard API at {server_url}: {e}", file=sys.stderr)
        sys.exit(1)


def cmd_register(args: argparse.Namespace) -> None:
    """Register a new dynamic compute node."""
    server_url = args.server_url.rstrip("/")
    payload = {
        "node_id": args.node_id,
        "gpu_type": args.gpu_type,
        "vram_gb": args.vram_gb,
        "cpu_cores": args.cpu_cores,
        "memory_gb": args.memory_gb,
        "status": args.status,
        "provider_type": args.provider_type,
        "execution_mode": args.execution_mode,
    }
    try:
        res = _send_request(f"{server_url}/api/compute/nodes", method="POST", data=payload)
        print(f" Successfully registered dynamic compute node '{args.node_id}':")
        print(json.dumps(res, indent=2))
    except Exception as e:
        print(f"Error registering node with dashboard API: {e}", file=sys.stderr)
        sys.exit(1)


def cmd_set_mode(args: argparse.Namespace) -> None:
    """Toggle execution mode globally or per-node."""
    server_url = args.server_url.rstrip("/")
    payload = {
        "execution_mode": args.mode,
        "node_id": args.node_id,
    }
    try:
        res = _send_request(f"{server_url}/api/compute/mode", method="PUT", data=payload)
        print(f"🔄 Successfully updated execution mode:")
        print(json.dumps(res, indent=2))
    except Exception as e:
        print(f"Error toggling execution mode: {e}", file=sys.stderr)
        sys.exit(1)


def build_parser() -> argparse.ArgumentParser:
    """Build CLI parser for compute control."""
    common_parser = argparse.ArgumentParser(add_help=False)
    common_parser.add_argument(
        "--server-url",
        default="http://127.0.0.1:8000",
        help="Observability dashboard server URL (default: http://127.0.0.1:8000)",
    )

    parser = argparse.ArgumentParser(
        description="Compute Control CLI for Dynamic ML Compute Management",
        prog="python -m scheduler.cli.compute_control",
        parents=[common_parser],
    )

    subparsers = parser.add_subparsers(dest="subcommand", help="Compute control subcommands")

    # list
    list_p = subparsers.add_parser("list", help="List registered compute nodes", parents=[common_parser])
    list_p.set_defaults(func=cmd_list)

    # register
    reg_p = subparsers.add_parser("register", help="Register a new compute node spec dynamically", parents=[common_parser])
    reg_p.add_argument("--node-id", required=True, help="Unique node identifier")
    reg_p.add_argument("--gpu-type", default="CPU_STANDARD", help="GPU/CPU accelerator type (e.g. GPU_A100_80GB)")
    reg_p.add_argument("--vram-gb", type=float, default=0.0, help="VRAM in GB")
    reg_p.add_argument("--cpu-cores", type=float, default=4.0, help="CPU core capacity")
    reg_p.add_argument("--memory-gb", type=float, default=16.0, help="System RAM in GB")
    reg_p.add_argument("--status", default="IDLE", choices=["IDLE", "BUSY", "PAUSED", "OFFLINE", "MAINTENANCE"])
    reg_p.add_argument("--provider-type", default="SIMULATED", choices=["SIMULATED", "GCP"])
    reg_p.add_argument("--execution-mode", default=None, choices=["SIMULATED", "REAL_GCP", "GCP"])
    reg_p.set_defaults(func=cmd_register)

    # set-mode / toggle-mode
    mode_p = subparsers.add_parser("set-mode", help="Toggle execution mode globally or per-node", parents=[common_parser])
    mode_p.add_argument("--mode", required=True, choices=["SIMULATED", "REAL_GCP", "GCP"], help="Target execution mode")
    mode_p.add_argument("--node-id", default=None, help="Optional node ID for per-node toggle (omitted = global)")
    mode_p.set_defaults(func=cmd_set_mode)

    return parser



def main() -> None:
    """CLI Entry point."""
    parser = build_parser()
    args = parser.parse_args()
    if not hasattr(args, "func"):
        parser.print_help()
        sys.exit(1)
    args.func(args)


if __name__ == "__main__":
    main()
